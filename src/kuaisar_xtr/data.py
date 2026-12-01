from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterator, NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .constants import EVENT_TS_COLUMN


ITEM_FEATURES = (
    "item_id",
    "first_level_category_name_en",
    "second_level_category_name_en",
    "item_type",
    "upload_type",
)
REC_FLAGS = ("click", "like", "follow", "forward", "search", "search_photo_related")
REC_FEATURES = (*ITEM_FEATURES, *REC_FLAGS, "playing_time_bucket", "duration_ms_bucket")
SEARCH_FEATURES = ("search_source", "item_id", "click_result_count", "result_count")
MERGED_FEATURES = (
    "event_type",
    *ITEM_FEATURES,
    *REC_FLAGS,
    "playing_time_bucket",
    "duration_ms_bucket",
    "search_source",
    "click_result_count",
    "result_count",
)


class SequenceBatch(NamedTuple):
    """Static prediction row plus leakage-safe recommendation/search histories."""

    static_features: torch.Tensor
    rec_history: torch.Tensor
    rec_lengths: torch.Tensor
    rec_time_buckets: torch.Tensor
    search_history: torch.Tensor
    search_lengths: torch.Tensor
    search_time_buckets: torch.Tensor
    merged_history: torch.Tensor
    merged_lengths: torch.Tensor
    negative_history: torch.Tensor | None


def _column_numpy(table: pa.Table, name: str, dtype: np.dtype) -> np.ndarray:
    return table[name].combine_chunks().to_numpy(zero_copy_only=False).astype(
        dtype, copy=False
    )


class SequenceHistoryStore:
    """In-memory immutable event index shared by all split datasets.

    Event files are sorted by user and time during preparation.  Each lookup
    uses ``side='left'`` so an event at the prediction timestamp is never part
    of its own history.
    """

    def __init__(
        self,
        data_dir: str | Path,
        rec_history_length: int = 50,
        search_history_length: int = 10,
        num_time_buckets: int = 65,
        seed: int = 42,
    ):
        if rec_history_length <= 0 or search_history_length <= 0:
            raise ValueError("history lengths must be positive")
        if num_time_buckets < 2:
            raise ValueError("num_time_buckets must include padding and one age bucket")
        self.root = Path(data_dir)
        self.rec_history_length = int(rec_history_length)
        self.search_history_length = int(search_history_length)
        self.num_time_buckets = int(num_time_buckets)
        self.seed = int(seed)
        manifest = json.loads(
            (self.root / "manifest.json").read_text(encoding="utf-8")
        )
        event_spec = manifest["events"]
        self.item_vocab_sizes = {
            name: int(event_spec["vocab_sizes"][name]) + 1
            for name in ITEM_FEATURES
        }
        self.num_items = self.item_vocab_sizes["item_id"] - 1
        search_source_size = int(event_spec["vocab_sizes"]["search_source"]) + 1
        self.rec_vocab_sizes = [
            *[self.item_vocab_sizes[name] for name in ITEM_FEATURES],
            *([3] * len(REC_FLAGS)),
            65,
            65,
        ]
        self.search_vocab_sizes = [search_source_size, self.item_vocab_sizes["item_id"], 5, 5]
        self.merged_vocab_sizes = [
            3,
            *[self.item_vocab_sizes[name] for name in ITEM_FEATURES],
            *([3] * len(REC_FLAGS)),
            65,
            65,
            search_source_size,
            5,
            5,
        ]

        train_items_table = pq.read_table(
            self.root / "original" / "train.parquet", columns=["item_id"]
        )
        self.negative_item_ids = np.sort(
            np.unique(_column_numpy(train_items_table, "item_id", np.int64))
        )
        self.negative_item_ids = self.negative_item_ids[
            self.negative_item_ids > 0
        ]

        rec = pq.read_table(
            self.root / event_spec["rec"]["path"],
            columns=["event_ts", *ITEM_FEATURES, *REC_FLAGS, "playing_time", "duration_ms"],
        )
        search = pq.read_table(
            self.root / event_spec["search"]["path"],
            columns=[
                "user_id", "search_session_id", "session_ts", "position",
                "search_source", "item_id", "click",
            ],
        )
        offsets = pq.read_table(self.root / event_spec["user_offsets"]["path"])

        self.rec_times = _column_numpy(rec, "event_ts", np.int64)
        self.rec_item_ids = _column_numpy(rec, "item_id", np.int64)
        self.rec_flags = np.stack(
            [_column_numpy(rec, name, np.int64) + 1 for name in REC_FLAGS], axis=1
        )
        self.rec_continuous = np.stack(
            [
                self._continuous_buckets(_column_numpy(rec, "playing_time", np.float64)),
                self._continuous_buckets(_column_numpy(rec, "duration_ms", np.float64)),
            ],
            axis=1,
        )

        search_users = _column_numpy(search, "user_id", np.int64)
        search_sessions = _column_numpy(search, "search_session_id", np.int64)
        session_starts = np.flatnonzero(
            np.r_[
                True,
                (search_users[1:] != search_users[:-1])
                | (search_sessions[1:] != search_sessions[:-1]),
            ]
        )
        session_stops = np.r_[session_starts[1:], len(search_users)]
        self.search_users = search_users[session_starts]
        self.search_times = _column_numpy(search, "session_ts", np.int64)[session_starts]
        search_sources = _column_numpy(search, "search_source", np.int64)[session_starts]
        first_items = _column_numpy(search, "item_id", np.int64)[session_starts]
        click_counts = np.add.reduceat(
            _column_numpy(search, "click", np.int64), session_starts
        )
        result_counts = session_stops - session_starts
        click_codes = np.minimum(click_counts, 3) + 1
        result_codes = np.select(
            [result_counts == 1, result_counts <= 5, result_counts <= 10],
            [1, 2, 3],
            default=4,
        )
        self.search_tokens = np.stack(
            [search_sources, first_items, click_codes, result_codes], axis=1
        ).astype(np.int64, copy=False)

        # A sampled negative is an item entity, so all of its side information
        # must come from the same item instead of sampling fields independently.
        self.item_features = np.zeros(
            (self.num_items + 1, len(ITEM_FEATURES)), dtype=np.int64
        )
        self.item_features[:, 0] = np.arange(self.num_items + 1)
        rec_ids = self.rec_item_ids
        for index, name in enumerate(ITEM_FEATURES[1:], start=1):
            values = _column_numpy(rec, name, np.int64)
            self.item_features[rec_ids, index] = values
        # Item 0 is padding/unknown even if a source row happened to carry data.
        self.item_features[0] = 0

        user_ids = _column_numpy(offsets, "user_id", np.int64)
        max_user = int(user_ids.max(initial=0))
        self.offsets = np.zeros((max_user + 1, 4), dtype=np.int64)
        for column, index in (("rec_start", 0), ("rec_end", 1)):
            self.offsets[user_ids, index] = _column_numpy(offsets, column, np.int64)

        session_counts = np.bincount(self.search_users, minlength=max_user + 1)
        session_ends = np.cumsum(session_counts, dtype=np.int64)
        self.offsets[:, 3] = session_ends
        self.offsets[:, 2] = session_ends - session_counts

    @staticmethod
    def _continuous_buckets(values_ms: np.ndarray) -> np.ndarray:
        values_s = np.maximum(np.nan_to_num(values_ms, nan=0.0), 0.0) / 1_000.0
        return np.minimum(
            np.floor(np.log2(1.0 + values_s)).astype(np.int64) + 1, 64
        )

    def _slice(
        self, user_id: int, cutoff: int, domain: str
    ) -> tuple[np.ndarray, np.ndarray]:
        if user_id <= 0 or user_id >= len(self.offsets):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        if domain == "rec":
            start, stop = self.offsets[user_id, :2]
            times, limit = self.rec_times, self.rec_history_length
        else:
            start, stop = self.offsets[user_id, 2:]
            times, limit = self.search_times, self.search_history_length
        eligible_stop = int(start) + int(
            np.searchsorted(times[int(start) : int(stop)], cutoff, side="left")
        )
        eligible_start = max(int(start), eligible_stop - limit)
        indices = np.arange(eligible_start, eligible_stop, dtype=np.int64)
        return times[eligible_start:eligible_stop], indices

    def _time_buckets(self, cutoff: int, times: np.ndarray) -> np.ndarray:
        if not len(times):
            return np.empty(0, dtype=np.int64)
        age_seconds = np.maximum((cutoff - times) / 1_000.0, 0.0)
        buckets = np.floor(np.log2(age_seconds + 1.0)).astype(np.int64) + 1
        return np.minimum(buckets, self.num_time_buckets - 1)

    def _rec_tokens(self, indices: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                self.item_features[self.rec_item_ids[indices]],
                self.rec_flags[indices],
                self.rec_continuous[indices],
            ],
            axis=1,
        )

    @staticmethod
    def _merged_rec(tokens: np.ndarray) -> np.ndarray:
        merged = np.zeros((len(tokens), len(MERGED_FEATURES)), dtype=np.int64)
        merged[:, 0] = 1
        merged[:, 1 : 1 + len(REC_FEATURES)] = tokens
        return merged

    @staticmethod
    def _merged_search(tokens: np.ndarray) -> np.ndarray:
        merged = np.zeros((len(tokens), len(MERGED_FEATURES)), dtype=np.int64)
        merged[:, 0] = 2
        merged[:, 1] = tokens[:, 1]
        merged[:, -3] = tokens[:, 0]
        merged[:, -2:] = tokens[:, 2:]
        return merged

    def _negative_features(
        self,
        positive: np.ndarray,
        times: np.ndarray,
        user_id: int,
    ) -> np.ndarray:
        result = positive.copy()
        pool = self.negative_item_ids
        if not len(pool) or not len(positive):
            return result
        positive_ids = positive[:, 1]
        valid = np.ones(len(positive), dtype=bool)
        sample_indices = (
            (
                np.asarray(times, dtype=np.uint64) * np.uint64(1_000_003)
                + np.uint64(user_id) * np.uint64(97)
                + np.arange(len(times), dtype=np.uint64) * np.uint64(53)
                + np.uint64(self.seed & 0xFFFFFFFF)
            )
            % np.uint64(len(pool))
        ).astype(np.int64)
        negative_ids = pool[sample_indices]
        collision = negative_ids == positive_ids
        if len(pool) > 1:
            negative_ids[collision] = pool[(sample_indices[collision] + 1) % len(pool)]
        else:
            valid &= ~collision
        rec_valid = valid & (positive[:, 0] == 1)
        search_valid = valid & (positive[:, 0] == 2)
        result[rec_valid, 1 : 1 + len(ITEM_FEATURES)] = self.item_features[
            negative_ids[rec_valid]
        ]
        # Search tokens intentionally expose only the first-result item ID;
        # adding category fields to negatives would create an auxiliary shortcut.
        result[search_valid, 1] = negative_ids[search_valid]
        return result

    def build_batch(
        self,
        static_features: np.ndarray,
        event_ts: np.ndarray,
        include_negative: bool,
    ) -> SequenceBatch:
        batch_size = len(static_features)
        rec_length = self.rec_history_length
        search_length = self.search_history_length
        merged_length = rec_length + search_length
        rec_history = np.zeros(
            (batch_size, rec_length, len(REC_FEATURES)), dtype=np.int64
        )
        search_history = np.zeros(
            (batch_size, search_length, len(SEARCH_FEATURES)), dtype=np.int64
        )
        rec_buckets = np.zeros((batch_size, rec_length), dtype=np.int64)
        search_buckets = np.zeros((batch_size, search_length), dtype=np.int64)
        rec_lengths = np.zeros(batch_size, dtype=np.int64)
        search_lengths = np.zeros(batch_size, dtype=np.int64)
        merged_history = np.zeros(
            (batch_size, merged_length, len(MERGED_FEATURES)), dtype=np.int64
        )
        merged_lengths = np.zeros(batch_size, dtype=np.int64)
        negative_history = np.zeros_like(merged_history) if include_negative else None

        for row, (user_id, cutoff) in enumerate(
            zip(static_features[:, 0], event_ts, strict=True)
        ):
            rec_times, rec_indices = self._slice(int(user_id), int(cutoff), "rec")
            search_times, search_indices = self._slice(
                int(user_id), int(cutoff), "search"
            )
            rec_count, search_count = len(rec_indices), len(search_indices)
            rec_lengths[row], search_lengths[row] = rec_count, search_count
            rec_tokens = self._rec_tokens(rec_indices)
            search_tokens = self.search_tokens[search_indices]
            if rec_count:
                rec_history[row, :rec_count] = rec_tokens
                rec_buckets[row, :rec_count] = self._time_buckets(
                    int(cutoff), rec_times
                )
            if search_count:
                search_history[row, :search_count] = search_tokens
                search_buckets[row, :search_count] = self._time_buckets(
                    int(cutoff), search_times
                )

            all_times = np.concatenate([rec_times, search_times])
            all_tokens = np.concatenate(
                [self._merged_rec(rec_tokens), self._merged_search(search_tokens)]
            )
            if len(all_times):
                order = np.argsort(all_times, kind="stable")
                all_times, positive = all_times[order], all_tokens[order]
                count = len(positive)
                merged_history[row, :count] = positive
                merged_lengths[row] = count
                if negative_history is not None:
                    negative_history[row, :count] = self._negative_features(
                        positive, all_times, int(user_id)
                    )

        def tensor(values: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(values)

        return SequenceBatch(
            static_features=tensor(static_features),
            rec_history=tensor(rec_history),
            rec_lengths=tensor(rec_lengths),
            rec_time_buckets=tensor(rec_buckets),
            search_history=tensor(search_history),
            search_lengths=tensor(search_lengths),
            search_time_buckets=tensor(search_buckets),
            merged_history=tensor(merged_history),
            merged_lengths=tensor(merged_lengths),
            negative_history=(
                tensor(negative_history) if negative_history is not None else None
            ),
        )


class ParquetBatchDataset(IterableDataset):
    """Row-group sharded iterable dataset that does not load the corpus in RAM."""

    def __init__(
        self,
        path: str | Path,
        features: list[str],
        label: str,
        batch_size: int,
        shuffle: bool,
        seed: int,
        drop_singleton: bool = False,
        sequence_store: SequenceHistoryStore | None = None,
        include_negative_history: bool = False,
    ):
        super().__init__()
        self.path, self.features, self.label = Path(path), features, label
        self.batch_size, self.shuffle, self.seed = batch_size, shuffle, seed
        self.drop_singleton = drop_singleton
        self.sequence_store = sequence_store
        self.include_negative_history = include_negative_history
        self.epoch = 0
        parquet = pq.ParquetFile(self.path)
        self.row_groups = list(range(parquet.metadata.num_row_groups))
        self.num_rows = parquet.metadata.num_rows

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return math.ceil(self.num_rows / self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        worker = get_worker_info()
        groups = self.row_groups.copy()
        if self.shuffle:
            np.random.default_rng(self.seed + self.epoch).shuffle(groups)
        if worker:
            groups = groups[worker.id :: worker.num_workers]
        parquet = pq.ParquetFile(self.path)
        columns = self.features + [self.label]
        if self.sequence_store is not None:
            columns.append(EVENT_TS_COLUMN)
        # Unknown labels are dropped before batching and rows carry over across row
        # groups, so sparse labels (END30 on the original split) still form full
        # batch_size batches instead of tiny, sometimes single-row, ones.
        pending: pa.Table | None = None
        for group in groups:
            table = parquet.read_row_group(group, columns=columns)
            table = table.filter(pc.is_valid(table[self.label]))
            if table.num_rows == 0:
                continue
            if self.shuffle:
                # Row-group order alone keeps on-disk ordering inside each batch.
                rng = np.random.default_rng([self.seed, self.epoch, group])
                table = table.take(rng.permutation(table.num_rows))
            pending = table if pending is None else pa.concat_tables([pending, table])
            while pending.num_rows >= self.batch_size:
                yield self._to_tensors(pending.slice(0, self.batch_size))
                pending = pending.slice(self.batch_size)
        # A single-row training batch breaks BatchNorm; evaluation keeps every row.
        if pending is not None and pending.num_rows and (not self.shuffle or pending.num_rows > 1):
            yield self._to_tensors(pending)

    def _to_tensors(
        self, table: pa.Table
    ) -> tuple[torch.Tensor | SequenceBatch, torch.Tensor]:
        frame = table.to_pandas()
        x = frame[self.features].to_numpy(dtype=np.int64, copy=True)
        y = frame[self.label].to_numpy(dtype=np.float32, copy=True)
        if self.sequence_store is None:
            inputs: torch.Tensor | SequenceBatch = torch.from_numpy(x)
        else:
            inputs = self.sequence_store.build_batch(
                x,
                frame[EVENT_TS_COLUMN].to_numpy(dtype=np.int64, copy=True),
                self.include_negative_history,
            )
        return inputs, torch.from_numpy(y)


def load_data_spec(data_dir: str | Path) -> tuple[list[str], list[int]]:
    manifest = json.loads((Path(data_dir) / "manifest.json").read_text(encoding="utf-8"))
    features = manifest["features"]
    vocab_sizes = [int(manifest["vocab_sizes"][name]) + 1 for name in features]
    return features, vocab_sizes


def split_path(data_dir: str | Path, regime: str, task: str, split: str) -> Path:
    root = Path(data_dir)
    if regime == "sampled_1_10" and split == "train":
        return root / regime / task / "train.parquet"
    if regime not in {"original", "sampled_1_10"}:
        raise ValueError(f"Unknown regime: {regime}")
    return root / "original" / f"{split}.parquet"
