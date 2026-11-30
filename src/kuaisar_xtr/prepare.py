from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb

from .constants import (
    ACTION_TASKS,
    CATEGORICAL_FEATURES,
    DEFAULT_HASH_BUCKETS,
    END_TASK,
    END_THRESHOLD_SECONDS,
    EVENT_TS_COLUMN,
    GRAPH_ACTION_FOR_TASK,
    TASKS,
)
from .utils import atomic_json_dump

# KuaiSAR ``time`` columns are Beijing local time (UTC+8) of the ms ``timestamp``.
_RAW_TZ = timezone(timedelta(hours=8))
_USER_COLS = ["onehot_feat1", "onehot_feat2", "search_active_level", "rec_active_level"]
_ITEM_COLS = ["first_level_category_name_en", "second_level_category_name_en", "item_type", "upload_type"]
_REC_FLAGS = ["click", "like", "follow", "forward", "search", "search_photo_related"]


def _q(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _hashed(expression: str, buckets: int) -> str:
    # Zero is reserved for missing/padding. DuckDB hash is deterministic.
    return f"CASE WHEN {expression} IS NULL THEN 0 ELSE 1 + hash(CAST({expression} AS VARCHAR)) % {buckets} END"


def _copy(con: duckdb.DuckDBPyConnection, query: str, dest: Path, params: list | None = None) -> None:
    con.execute(
        f"COPY ({query}) TO '{_q(dest)}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)",
        params or [],
    )


def _code_table(con: duckdb.DuckDBPyConnection, name: str, column: str) -> dict[str, int]:
    """Dense 1-based codes for a small string vocabulary of src_inter (0 = missing)."""
    con.execute(f"""
        CREATE OR REPLACE TABLE {name} AS
        SELECT value, CAST(row_number() OVER (ORDER BY value) AS INTEGER) AS code
        FROM (SELECT DISTINCT {column} AS value FROM src WHERE {column} IS NOT NULL)
    """)
    return {value: int(code) for value, code in con.execute(f"SELECT value, code FROM {name} ORDER BY code").fetchall()}


def prepare_dataset(
    raw_dir: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    negative_ratio: int = 10,
    seed: int = 42,
    overwrite: bool = False,
) -> dict:
    """Build leakage-safe temporal splits, train-only 1:N samples and history tables.

    Expected raw files are ``rec_inter.csv``, ``src_inter.csv``,
    ``user_features.csv`` and ``item_features.csv``.

    Every ``rec_inter`` exposure is a prediction row with four action labels and
    one ``end_30m`` label. Activity events are recommendation blocks (distinct
    ``(user_id, timestamp)``) and search sessions (distinct
    ``(user_id, search_session_id)``). ``end_30m`` is 1 when the user's next
    activity strictly after the exposure block is more than 30 minutes away, or
    when there is none and the observation window still has more than 30
    minutes left; otherwise a missing next activity is unknown (NULL).

    ``events/`` holds full-period, per-user time-ordered recommendation and
    search histories plus row offsets, so loaders can cut "events before
    ``event_ts``" sequences of any length without re-running preparation.
    """
    if not 0 < train_ratio < 1 or not 0 <= valid_ratio < 1 or train_ratio + valid_ratio >= 1:
        raise ValueError("Require 0 < train_ratio and train_ratio + valid_ratio < 1")
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    names = ("rec_inter.csv", "src_inter.csv", "user_features.csv", "item_features.csv")
    required = [raw_dir / name for name in names]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing KuaiSAR files: {missing}")
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{output_dir} is not empty; pass --overwrite")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(output_dir / "prepare.duckdb"))
    con.execute("PRAGMA threads=4")
    rec, src, users, items = map(_q, required)
    # Raw logs are materialized with insertion order preserved so ``rowid`` keeps
    # the file order (display order inside a block / result position in a session).
    con.execute("PRAGMA preserve_insertion_order=true")
    con.execute(f"CREATE OR REPLACE TABLE rec AS SELECT * FROM read_csv_auto('{rec}', header=true)")
    con.execute(f"CREATE OR REPLACE TABLE src AS SELECT * FROM read_csv_auto('{src}', header=true)")
    con.execute("PRAGMA preserve_insertion_order=false")
    con.execute(f"CREATE OR REPLACE VIEW users AS SELECT * FROM read_csv_auto('{users}', header=true)")
    con.execute(f"CREATE OR REPLACE VIEW items AS SELECT * FROM read_csv_auto('{items}', header=true)")
    expected_columns = {
        "rec": {"user_id", "item_id", "time", "timestamp", "duration_ms", "playing_time", *_REC_FLAGS},
        "src": {
            "user_id", "search_session_id", "search_session_timestamp", "search_session_source",
            "keyword", "item_id", "click_cnt", "item_type",
        },
        "users": {"user_id", *_USER_COLS},
        "items": {"item_id", *_ITEM_COLS},
    }
    for view, expected in expected_columns.items():
        actual = {row[0] for row in con.execute(f"DESCRIBE {view}").fetchall()}
        if missing_columns := expected - actual:
            con.close()
            raise ValueError(f"{view} is missing columns: {sorted(missing_columns)}")
    con.execute("""
        CREATE OR REPLACE TABLE timed AS
        SELECT r.*, r.rowid AS rec_row, CAST(r.time AS TIMESTAMP) AS event_time,
               CAST(r.timestamp AS BIGINT) AS event_ts
        FROM rec r
    """)

    # --- END label -----------------------------------------------------------
    # Rows sharing (user_id, timestamp) were served in one request, so a block,
    # not a row, is the unit of activity; its own rows never count as "next".
    threshold_ms = END_THRESHOLD_SECONDS * 1000
    con.execute("CREATE OR REPLACE TABLE rec_blocks AS SELECT DISTINCT user_id, event_ts FROM timed")
    con.execute("""
        CREATE OR REPLACE TABLE search_sessions AS
        SELECT user_id, search_session_id, min(CAST(search_session_timestamp AS BIGINT)) AS session_ts
        FROM src GROUP BY user_id, search_session_id
    """)
    con.execute("""
        CREATE OR REPLACE TABLE activity AS
        SELECT user_id, event_ts AS ts FROM rec_blocks
        UNION ALL
        SELECT user_id, session_ts AS ts FROM search_sessions
    """)
    observation_end_ts = int(con.execute("SELECT max(ts) FROM activity").fetchone()[0])
    con.execute(f"""
        CREATE OR REPLACE TABLE end_labels AS
        SELECT b.user_id, b.event_ts,
               CASE WHEN a.ts IS NOT NULL THEN CAST(a.ts - b.event_ts > {threshold_ms} AS TINYINT)
                    WHEN {observation_end_ts} - b.event_ts > {threshold_ms} THEN CAST(1 AS TINYINT)
                    ELSE NULL END AS {_ident(END_TASK)},
               a.ts IS NULL AS no_next_activity
        FROM rec_blocks b
        ASOF LEFT JOIN activity a ON b.user_id = a.user_id AND a.ts > b.event_ts
    """)

    # --- ID maps -------------------------------------------------------------
    # Collision-free, compact entity IDs are required for a real user-item graph.
    # Recommendation items take 1..num_rec_items (the static-feature vocabulary);
    # items seen only in search results are appended after them for histories.
    # src_inter item_id 0 is a placeholder (UNKNOWN/LIVE/ADVERT results) -> missing.
    con.execute("""
        CREATE OR REPLACE TABLE user_id_map AS
        SELECT user_id, row_number() OVER (ORDER BY user_id) AS graph_id
        FROM (SELECT DISTINCT user_id FROM rec WHERE user_id IS NOT NULL)
    """)
    con.execute("""
        CREATE OR REPLACE TABLE item_id_map AS
        WITH rec_items AS (SELECT DISTINCT item_id FROM rec WHERE item_id IS NOT NULL),
        search_only AS (
            SELECT DISTINCT item_id FROM src
            WHERE item_id IS NOT NULL AND item_id <> 0 AND item_id NOT IN (SELECT item_id FROM rec_items)
        )
        SELECT item_id, row_number() OVER (ORDER BY item_id) AS graph_id FROM rec_items
        UNION ALL
        SELECT item_id, (SELECT count(*) FROM rec_items) + row_number() OVER (ORDER BY item_id) AS graph_id
        FROM search_only
    """)

    # --- prediction rows -----------------------------------------------------
    feature_exprs = [
        "CAST(um.graph_id AS BIGINT) AS user_id",
        "CAST(im.graph_id AS BIGINT) AS item_id",
    ]
    feature_exprs += [f"{_hashed('u.' + c, DEFAULT_HASH_BUCKETS[c])} AS {c}" for c in _USER_COLS]
    feature_exprs += [f"{_hashed('i.' + c, DEFAULT_HASH_BUCKETS[c])} AS {c}" for c in _ITEM_COLS]
    feature_exprs += [
        "1 + hour(t.event_time) AS event_hour",
        "1 + dayofweek(t.event_time) AS event_dow",
    ]
    action_exprs = [f"CAST(COALESCE(t.{_ident(task)}, 0) > 0 AS TINYINT) AS {_ident(task)}" for task in ACTION_TASKS]
    con.execute(f"""
        CREATE OR REPLACE TABLE examples AS
        SELECT {', '.join(feature_exprs + action_exprs)}, e.{_ident(END_TASK)},
               e.no_next_activity, t.event_time, t.event_ts AS {_ident(EVENT_TS_COLUMN)}
        FROM timed t
        JOIN user_id_map um ON t.user_id = um.user_id
        JOIN item_id_map im ON t.item_id = im.item_id
        JOIN end_labels e ON t.user_id = e.user_id AND t.event_ts = e.event_ts
        LEFT JOIN users u ON t.user_id = u.user_id
        LEFT JOIN items i ON t.item_id = i.item_id
    """)
    train_cut, valid_cut = con.execute(
        "SELECT quantile_cont(event_time, ?), quantile_cont(event_time, ?) FROM examples",
        [train_ratio, train_ratio + valid_ratio],
    ).fetchone()
    split_predicates = {
        "train": "event_time < ?",
        "valid": "event_time >= ? AND event_time < ?",
        "test": "event_time >= ?",
    }
    split_args = {"train": [train_cut], "valid": [train_cut, valid_cut], "test": [valid_cut]}
    # event_ts is metadata for history lookup, never a model feature.
    columns = CATEGORICAL_FEATURES + list(TASKS) + [EVENT_TS_COLUMN]
    selected_columns = ", ".join(_ident(column) for column in columns)
    (output_dir / "original").mkdir(exist_ok=True)
    for split, predicate in split_predicates.items():
        _copy(con, f"SELECT {selected_columns} FROM examples WHERE {predicate}",
              output_dir / "original" / f"{split}.parquet", split_args[split])

    graph_dir = output_dir / "graphs"
    graph_dir.mkdir(exist_ok=True)
    graph_stats = {}
    for action in ACTION_TASKS:
        action_id = _ident(action)
        con.execute(f"""
            COPY (
                SELECT DISTINCT user_id, item_id
                FROM examples
                WHERE event_time < ? AND {action_id} = 1
            ) TO '{_q(graph_dir / f"{action}.parquet")}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """, [train_cut])
        graph_stats[action] = {
            "path": f"graphs/{action}.parquet",
            "edges": int(con.execute(
                f"SELECT count(*) FROM (SELECT DISTINCT user_id, item_id FROM examples WHERE event_time < ? AND {action_id}=1)",
                [train_cut],
            ).fetchone()[0]),
        }
    # Balanced variants reuse untouched validation/test sets; only training is sampled.
    for task in TASKS:
        task_dir = output_dir / "sampled_1_10" / task
        task_dir.mkdir(parents=True, exist_ok=True)
        task_id = _ident(task)
        _copy(con, f"""
            WITH eligible AS (
                SELECT * FROM examples WHERE event_time < ? AND {task_id} IS NOT NULL
            ), ranked AS (
                SELECT *,
                       row_number() OVER (PARTITION BY {task_id} ORDER BY hash(user_id, item_id, event_time, {seed})) AS class_rank,
                       sum({task_id}) OVER () AS positive_count
                FROM eligible
            )
            SELECT {selected_columns} FROM ranked
            WHERE {task_id}=1 OR class_rank <= {negative_ratio} * positive_count
            -- The class-partitioned window emits rows grouped by label; without a
            -- deterministic shuffle, row groups (and batches) become single-class.
            ORDER BY hash(user_id, item_id, event_time, {seed}, 'row_order')
        """, task_dir / "train.parquet", [train_cut])

    # --- history tables ------------------------------------------------------
    # Full period (not split): a valid/test row may look back into train time.
    # Loaders must only use events with time < event_ts of the predicted row.
    events_dir = output_dir / "events"
    events_dir.mkdir(exist_ok=True)
    item_cat_exprs = [f"{_hashed('i.' + c, DEFAULT_HASH_BUCKETS[c])} AS {c}" for c in _ITEM_COLS]
    flag_exprs = [f"CAST(COALESCE(t.{_ident(c)}, 0) > 0 AS TINYINT) AS {_ident(c)}" for c in _REC_FLAGS]
    con.execute(f"""
        CREATE OR REPLACE TABLE rec_events AS
        SELECT CAST(um.graph_id AS BIGINT) AS user_id, t.event_ts, CAST(im.graph_id AS BIGINT) AS item_id,
               {', '.join(item_cat_exprs + flag_exprs)},
               t.playing_time, t.duration_ms, t.rec_row
        FROM timed t
        JOIN user_id_map um ON t.user_id = um.user_id
        JOIN item_id_map im ON t.item_id = im.item_id
        LEFT JOIN items i ON t.item_id = i.item_id
    """)
    search_sources = _code_table(con, "search_source_codes", "search_session_source")
    search_item_types = _code_table(con, "search_item_type_codes", "item_type")
    con.execute("""
        CREATE OR REPLACE TABLE search_events AS
        SELECT CAST(um.graph_id AS BIGINT) AS user_id, s.search_session_id,
               CAST(s.search_session_timestamp AS BIGINT) AS session_ts,
               CAST(row_number() OVER (PARTITION BY s.user_id, s.search_session_id ORDER BY s.rowid) - 1 AS INTEGER) AS position,
               COALESCE(sc.code, 0) AS search_source,
               CAST(s.keyword AS BIGINT[]) AS keyword,
               CASE WHEN s.item_id IS NULL OR s.item_id = 0 THEN 0 ELSE CAST(COALESCE(im.graph_id, 0) AS BIGINT) END AS item_id,
               COALESCE(tc.code, 0) AS item_type,
               CAST(COALESCE(s.click_cnt, 0) > 0 AS TINYINT) AS click,
               CAST(COALESCE(s.click_cnt, 0) AS INTEGER) AS click_cnt
        FROM src s
        JOIN user_id_map um ON s.user_id = um.user_id
        LEFT JOIN item_id_map im ON s.item_id = im.item_id
        LEFT JOIN search_source_codes sc ON s.search_session_source = sc.value
        LEFT JOIN search_item_type_codes tc ON s.item_type = tc.value
    """)
    rec_event_columns = ["user_id", "event_ts", "item_id", *_ITEM_COLS, *_REC_FLAGS, "playing_time", "duration_ms"]
    search_event_columns = [
        "user_id", "search_session_id", "session_ts", "position", "search_source",
        "keyword", "item_id", "item_type", "click", "click_cnt",
    ]
    _copy(con, f"SELECT {', '.join(map(_ident, rec_event_columns))} FROM rec_events ORDER BY user_id, event_ts, rec_row",
          events_dir / "rec_events.parquet")
    _copy(con, f"SELECT {', '.join(map(_ident, search_event_columns))} FROM search_events "
               "ORDER BY user_id, session_ts, search_session_id, position",
          events_dir / "search_events.parquet")
    # Files are sorted by encoded user_id, so cumulative counts give [start, end).
    _copy(con, """
        WITH rc AS (SELECT user_id, count(*) AS n FROM rec_events GROUP BY user_id),
        sc AS (SELECT user_id, count(*) AS n FROM search_events GROUP BY user_id),
        joined AS (
            SELECT CAST(um.graph_id AS BIGINT) AS user_id, COALESCE(rc.n, 0) AS rec_n, COALESCE(sc.n, 0) AS search_n
            FROM user_id_map um
            LEFT JOIN rc ON rc.user_id = um.graph_id
            LEFT JOIN sc ON sc.user_id = um.graph_id
        )
        SELECT user_id,
               CAST(sum(rec_n) OVER w - rec_n AS BIGINT) AS rec_start,
               CAST(sum(rec_n) OVER w AS BIGINT) AS rec_end,
               CAST(sum(search_n) OVER w - search_n AS BIGINT) AS search_start,
               CAST(sum(search_n) OVER w AS BIGINT) AS search_end
        FROM joined
        WINDOW w AS (ORDER BY user_id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        ORDER BY user_id
    """, events_dir / "user_offsets.parquet")

    # --- manifest ------------------------------------------------------------
    stats = {}
    for task in TASKS:
        stats[task] = {}
        for split, predicate in split_predicates.items():
            task_id = _ident(task)
            n, pos = con.execute(f"SELECT count({task_id}), sum({task_id}) FROM examples WHERE {predicate}", split_args[split]).fetchone()
            stats[task][split] = {"rows": int(n or 0), "positive": int(pos or 0), "positive_rate": float(pos / n) if n else None}
    end_id = _ident(END_TASK)
    end_breakdown = con.execute(f"""
        SELECT count(*) FILTER (WHERE {end_id} = 1 AND NOT no_next_activity),
               count(*) FILTER (WHERE {end_id} = 1 AND no_next_activity),
               count(*) FILTER (WHERE {end_id} = 0),
               count(*) FILTER (WHERE {end_id} IS NULL)
        FROM examples
    """).fetchone()
    num_users = int(con.execute("SELECT count(*) FROM user_id_map").fetchone()[0])
    num_rec_items = int(con.execute("SELECT count(DISTINCT item_id) FROM rec WHERE item_id IS NOT NULL").fetchone()[0])
    num_items = int(con.execute("SELECT count(*) FROM item_id_map").fetchone()[0])
    vocab_sizes = {**DEFAULT_HASH_BUCKETS, "user_id": num_users, "item_id": num_rec_items}
    num_rec_blocks = int(con.execute("SELECT count(*) FROM rec_blocks").fetchone()[0])
    num_search_sessions = int(con.execute("SELECT count(*) FROM search_sessions").fetchone()[0])
    rec_event_rows = int(con.execute("SELECT count(*) FROM rec_events").fetchone()[0])
    search_event_rows = int(con.execute("SELECT count(*) FROM search_events").fetchone()[0])
    keyword_max = con.execute("SELECT max(list_max(keyword)) FROM search_events").fetchone()[0]
    observation_end = datetime.fromtimestamp(observation_end_ts / 1000, tz=_RAW_TZ)
    manifest = {
        "version": 3, "features": CATEGORICAL_FEATURES, "vocab_sizes": vocab_sizes,
        "tasks": list(TASKS), "action_tasks": list(ACTION_TASKS),
        "metadata_columns": {EVENT_TS_COLUMN: "exposure time in ms (rec_inter.timestamp); history cut point, not a feature"},
        "end_definition": {
            "task": END_TASK,
            "population": "every rec_inter exposure",
            "threshold_seconds": END_THRESHOLD_SECONDS,
            "comparison": "gap > threshold",
            "activity_events": {
                "recommendation": "distinct (user_id, timestamp) blocks of rec_inter",
                "search": "distinct (user_id, search_session_id) sessions of src_inter at min(search_session_timestamp)",
            },
            "next_activity": "earliest activity of the same user strictly after the exposure block timestamp",
            "no_next_activity": "1 if observation_end - event_ts > threshold, else unknown",
            "unknown_label": "NULL; excluded from training and evaluation",
            "observation_end_ts": observation_end_ts,
            "observation_end_utc8": observation_end.isoformat(),
            "counts": {
                "end_by_gap": int(end_breakdown[0]),
                "end_by_observation_end": int(end_breakdown[1]),
                "not_end": int(end_breakdown[2]),
                "unknown": int(end_breakdown[3]),
            },
            "activity_counts": {"recommendation_blocks": num_rec_blocks, "search_sessions": num_search_sessions},
        },
        "split": {"method": "global_time", "train_cut": str(train_cut), "valid_cut": str(valid_cut)},
        "sampling": {
            "method": "deterministic_hash_rank", "negative_ratio": negative_ratio, "train_only": True,
            "row_order": "deterministic_hash_shuffle",
        },
        "id_mapping": {
            "method": "contiguous_full_corpus_entities", "padding_id": 0, "hash_collisions": False,
            "item_id": "rec_inter items take 1..num_rec_items; search-only items follow",
            "search_item_id_zero": "src_inter item_id 0 is a placeholder and maps to 0 (missing)",
        },
        "lightgcn_graphs": {
            "definition": "distinct positive action edges from train split only",
            "task_to_action": GRAPH_ACTION_FOR_TASK,
            "actions": graph_stats,
        },
        "events": {
            "split": "none (full period); use only events strictly before the row's event_ts",
            "rec": {
                "path": "events/rec_events.parquet", "rows": rec_event_rows,
                "order": ["user_id", "event_ts", "rec_inter file order"],
                "columns": rec_event_columns,
                "notes": "one row per rec_inter exposure; categories hashed like static features; "
                         "flags are 0/1; playing_time and duration_ms are raw ms",
            },
            "search": {
                "path": "events/search_events.parquet", "rows": search_event_rows,
                "order": ["user_id", "session_ts", "search_session_id", "position"],
                "columns": search_event_columns,
                "notes": "one row per shown result in a search session; position is the 0-based "
                         "src_inter file order within the session; keyword is the raw hashed token list",
            },
            "user_offsets": {
                "path": "events/user_offsets.parquet",
                "columns": ["user_id", "rec_start", "rec_end", "search_start", "search_end"],
                "notes": "row ranges [start, end) of each user in the files above",
            },
            "sequence_rule": {
                "recommendation": "rec_events of the user with event_ts < row event_ts",
                "search": "search_events of the user with session_ts < row event_ts",
                "range_and_length": "not fixed here; see docs/SEQUENCE_BASELINE_GUIDE.md",
            },
            "vocab_sizes": {
                "user_id": num_users, "item_id": num_items,
                **{c: DEFAULT_HASH_BUCKETS[c] for c in _ITEM_COLS},
                "search_source": len(search_sources), "search_item_type": len(search_item_types),
                "keyword_max_token": int(keyword_max) if keyword_max is not None else None,
            },
            "search_source_codes": search_sources,
            "search_item_type_codes": search_item_types,
        },
        "stats": stats,
    }
    atomic_json_dump(manifest, output_dir / "manifest.json")
    con.close()
    return manifest
