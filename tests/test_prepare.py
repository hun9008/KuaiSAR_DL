from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import torch

from kuaisar_xtr.prepare import prepare_dataset
from kuaisar_xtr.config import ExperimentConfig
from kuaisar_xtr.trainer import run_experiment
from kuaisar_xtr.data import SequenceHistoryStore

MINUTE_MS = 60_000
BASE_MS = 1_767_225_600_000  # 2026-01-01 00:00:00 UTC


def _time(ms: int) -> pd.Timestamp:
    # KuaiSAR ``time`` is Beijing local time (UTC+8) of the ms ``timestamp``.
    return pd.Timestamp(ms, unit="ms") + pd.Timedelta(hours=8)


def _rec_row(user_id: int, item_id: int, ms: int, **flags) -> dict:
    row = {
        "user_id": user_id, "item_id": item_id, "duration_ms": 10_000.0, "playing_time": 5_000.0,
        "timestamp": float(ms), "forward": 0, "like": 0, "follow": 0, "search_photo_related": 0,
        "search": 0, "click": 0, "time": _time(ms),
    }
    row.update({key: int(value) for key, value in flags.items()})
    return row


def _src_row(user_id: int, session_id: int, ms: int, item_id: int, **extra) -> dict:
    row = {
        "user_id": user_id, "search_session_id": session_id, "search_session_timestamp": float(ms),
        "search_session_source": "USER_INPUT", "keyword": "[5, 6]", "item_id": item_id,
        "click_cnt": 0, "item_type": "VIDEO", "time": _time(ms),
    }
    row.update(extra)
    return row


def _write_raw(raw: Path, rec_rows: list[dict], src_rows: list[dict], num_users: int, num_items: int) -> None:
    raw.mkdir()
    pd.DataFrame({
        "user_id": range(1, num_users + 1), "onehot_feat1": 1, "onehot_feat2": 2,
        "search_active_level": 1, "rec_active_level": 2,
    }).to_csv(raw / "user_features.csv", index=False)
    pd.DataFrame({
        "item_id": range(1, num_items + 1),
        "first_level_category_name_en": ["a", "b"] * (num_items // 2) + ["a"] * (num_items % 2),
        "second_level_category_name_en": "x", "item_type": "video", "upload_type": "normal",
    }).to_csv(raw / "item_features.csv", index=False)
    pd.DataFrame(rec_rows).to_csv(raw / "rec_inter.csv", index=False)
    pd.DataFrame(src_rows).to_csv(raw / "src_inter.csv", index=False)


def _all_rows(output: Path) -> pd.DataFrame:
    return pd.concat(
        [pd.read_parquet(output / "original" / f"{split}.parquet") for split in ("train", "valid", "test")],
        ignore_index=True,
    )


def test_prepare_dataset_end_to_end(tmp_path: Path) -> None:
    rec_rows, src_rows = [], []
    elapsed_ms = 0
    for index in range(80):
        # Per-user next-event gaps alternate across/below the 30-minute boundary.
        elapsed_ms += (2_400 if index % 8 == 0 else 30) * 1000
        rec_rows.append(_rec_row(
            index % 4 + 1, index % 12 + 1, BASE_MS + elapsed_ms,
            like=index % 5 == 0, search=index % 7 == 0, follow=index % 9 == 0,
            forward=index % 11 == 0, click=index % 2 == 0,
        ))
    for session in range(6):
        src_rows.append(_src_row(session % 4 + 1, session + 1, BASE_MS + session * 20 * MINUTE_MS, item_id=session + 1))
    raw = tmp_path / "raw"
    _write_raw(raw, rec_rows, src_rows, num_users=4, num_items=12)
    output = tmp_path / "processed"
    manifest = prepare_dataset(raw, output)
    assert (output / "original/train.parquet").exists()
    assert (output / "sampled_1_10/like/train.parquet").exists()
    assert (output / "sampled_1_10/end_30m/train.parquet").exists()
    assert manifest["version"] == 5
    assert manifest["id_mapping"]["hash_collisions"] is False
    assert manifest["sampling"]["train_only"] is True
    assert manifest["tasks"] == ["click", "like", "search", "follow", "forward", "end_30m"]
    original = pd.read_parquet(output / "original/train.parquet")
    assert list(original.columns) == manifest["features"] + manifest["tasks"] + ["event_ts"]
    assert original["user_id"].between(1, 4).all()
    assert original["item_id"].between(1, 12).all()
    assert set(original["click"].unique()) <= {0, 1}
    assert original["end_30m"].dropna().nunique() == 2
    sampled = pd.read_parquet(output / "sampled_1_10/like/train.parquet")
    positives = int(sampled["like"].sum())
    assert len(sampled) - positives <= positives * 10
    # Sampled rows must not be stored grouped by label (single-class batches).
    label_order = sampled["like"].tolist()
    assert label_order != sorted(label_order) and label_order != sorted(label_order, reverse=True)
    assert pd.read_parquet(output / "sampled_1_10/end_30m/train.parquet")["end_30m"].notna().all()
    result = run_experiment(ExperimentConfig(
        model="dcnv2", task="end_30m", data_dir=str(output),
        output_dir=str(tmp_path / "runs"), batch_size=16, epochs=1,
        patience=1, embedding_dim=4, hidden_dims=(8,), num_workers=0,
        device="cpu", max_train_steps=2,
    ))
    assert result["test_rows"] > 0

    # Every history-aware model must be runnable from the same prepared event
    # tables and strict timestamp cutoff, including DIEN's auxiliary samples.
    for model in ("din", "dien", "hyformer"):
        result = run_experiment(ExperimentConfig(
            model=model, task="end_30m", data_dir=str(output),
            output_dir=str(tmp_path / "runs"), batch_size=16, epochs=1,
            patience=1, embedding_dim=4, hidden_dims=(8,), num_workers=0,
            device="cpu", max_train_steps=1, rec_history_length=4,
            search_history_length=2,
            wide_cross_bucket_size=101,
        ))
        assert result["test_rows"] > 0


def test_end_label_uses_blocks_search_sessions_and_observation_end(tmp_path: Path) -> None:
    m = MINUTE_MS
    rec_rows = [
        # user 1
        _rec_row(1, 1, BASE_MS + 0, like=True), _rec_row(1, 2, BASE_MS + 0),  # A -> B in 10m: 0
        _rec_row(1, 3, BASE_MS + 10 * m),        # B -> R at +50m (40m) but search at +30m (20m): 0
        _rec_row(1, 4, BASE_MS + 50 * m),        # C -> D exactly 30m: 0 (not "> 30m")
        _rec_row(1, 5, BASE_MS + 80 * m),        # D -> E 30m + 1ms: 1
        _rec_row(1, 6, BASE_MS + 110 * m + 1),   # E: last, 190m before observation end: 1
        # user 2
        _rec_row(2, 1, BASE_MS + 200 * m),       # 100m to next: 1
        _rec_row(2, 2, BASE_MS + 300 * m),       # observation end itself: unknown
        # user 3: exactly 30m before observation end -> unknown; user 4: 31m -> 1
        _rec_row(3, 3, BASE_MS + 270 * m),
        _rec_row(4, 4, BASE_MS + 269 * m),
        # user 5: two rows in one block, next block 60m later -> both 1 (same block is not "next")
        _rec_row(5, 1, BASE_MS + 0), _rec_row(5, 2, BASE_MS + 0), _rec_row(5, 3, BASE_MS + 60 * m),
    ]
    src_rows = [
        _src_row(1, 7, BASE_MS + 30 * m, item_id=0, item_type="UNKNOWN", search_session_source="HISTORY"),
        _src_row(1, 7, BASE_MS + 30 * m, item_id=99, click_cnt=2, search_session_source="HISTORY"),
        _src_row(2, 1, BASE_MS + 5 * m, item_id=3, keyword="[7]"),
    ]
    raw = tmp_path / "raw"
    _write_raw(raw, rec_rows, src_rows, num_users=5, num_items=6)
    output = tmp_path / "processed"
    manifest = prepare_dataset(raw, output)
    rows = _all_rows(output)
    label = {(int(r.user_id), int(r.item_id), int(r.event_ts)): r.end_30m for r in rows.itertuples()}

    def end(user: int, item: int, minutes: float, extra_ms: int = 0):
        value = label[(user, item, BASE_MS + int(minutes * m) + extra_ms)]
        return None if pd.isna(value) else int(value)

    assert end(1, 1, 0) == 0 and end(1, 2, 0) == 0
    assert end(1, 3, 10) == 0
    assert end(1, 4, 50) == 0
    assert end(1, 5, 80) == 1
    assert end(1, 6, 110, 1) == 1
    assert end(2, 1, 200) == 1
    assert end(2, 2, 300) is None
    assert end(3, 3, 270) is None
    assert end(4, 4, 269) == 1
    assert end(5, 1, 0) == 1 and end(5, 2, 0) == 1
    assert end(5, 3, 60) == 1
    counts = manifest["end_definition"]["counts"]
    assert counts == {"end_by_gap": 4, "end_by_observation_end": 3, "not_end": 4, "unknown": 2}
    assert manifest["end_definition"]["observation_end_ts"] == BASE_MS + 300 * m

    # Items seen only in search results extend the vocabulary after the rec items.
    assert manifest["vocab_sizes"]["item_id"] == 6
    assert manifest["events"]["vocab_sizes"]["item_id"] == 7
    rec_events = pd.read_parquet(output / "events/rec_events.parquet")
    search_events = pd.read_parquet(output / "events/search_events.parquet")
    offsets = pd.read_parquet(output / "events/user_offsets.parquet")
    assert len(rec_events) == len(rec_rows) and len(search_events) == len(src_rows)
    assert rec_events[["user_id", "event_ts"]].equals(
        rec_events[["user_id", "event_ts"]].sort_values(["user_id", "event_ts"], kind="stable").reset_index(drop=True)
    )
    assert rec_events.loc[rec_events["user_id"] == 1, "like"].tolist() == [1, 0, 0, 0, 0, 0]
    assert offsets["user_id"].tolist() == [1, 2, 3, 4, 5]
    for row in offsets.itertuples():
        assert (rec_events.iloc[row.rec_start:row.rec_end]["user_id"] == row.user_id).all()
        assert row.rec_end - row.rec_start == int((rec_events["user_id"] == row.user_id).sum())
        assert row.search_end - row.search_start == int((search_events["user_id"] == row.user_id).sum())
    user1_search = search_events.iloc[offsets.loc[0, "search_start"]:offsets.loc[0, "search_end"]]
    assert user1_search["position"].tolist() == [0, 1]
    assert user1_search["item_id"].tolist() == [0, 7]  # placeholder 0 -> missing, search-only 99 -> 7
    assert user1_search["click"].tolist() == [0, 1]
    assert [list(k) for k in user1_search["keyword"]] == [[5, 6], [5, 6]]
    codes = manifest["events"]["search_source_codes"]
    assert set(codes) == {"HISTORY", "USER_INPUT"}
    assert user1_search["search_source"].tolist() == [codes["HISTORY"]] * 2
    assert pq.ParquetFile(output / "events/search_events.parquet").schema_arrow.field("keyword").type.value_type.bit_width == 64

    store = SequenceHistoryStore(
        output, rec_history_length=3, search_history_length=2, seed=7
    )
    prediction = rows.loc[
        (rows["user_id"] == 1) & (rows["event_ts"] == BASE_MS + 50 * m)
    ].iloc[[0]]
    batch = store.build_batch(
        prediction[manifest["features"]].to_numpy(dtype="int64"),
        prediction["event_ts"].to_numpy(dtype="int64"),
        include_negative=True,
    )
    assert batch.rec_lengths.item() == 3
    assert batch.search_lengths.item() == 1  # two result rows -> one session token
    search_token = batch.search_history[0, 0].tolist()
    assert search_token == [codes["HISTORY"], 0, 2, 2]
    assert batch.search_time_buckets[0, 0].item() == 11  # log2(20 minutes in seconds)
    assert batch.merged_lengths.item() >= batch.rec_lengths.item()
    valid_tokens = batch.merged_history[0, : batch.merged_lengths.item()]
    assert set(valid_tokens[:, 0].tolist()) == {1, 2}
    positive_items = valid_tokens[:, 1]
    negative_items = batch.negative_history[
        0, : batch.merged_lengths.item(), 1
    ]
    assert torch.all(negative_items != positive_items)
    negative_tokens = batch.negative_history[0, : batch.merged_lengths.item()]
    search_mask = valid_tokens[:, 0] == 2
    assert torch.equal(negative_tokens[search_mask, 0], valid_tokens[search_mask, 0])
    assert torch.equal(negative_tokens[search_mask, 2:], valid_tokens[search_mask, 2:])
