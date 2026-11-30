#!/usr/bin/env python3
"""Recompute every number quoted in docs/DATA_PROCESSING.md.

Reads the raw KuaiSAR v2 CSVs and the prepared ``data/processed`` output and
writes one JSON file, so report tables can be regenerated after any change to
the preparation code. Times are reported in Beijing time (UTC+8), the zone of
the raw ``time`` columns.

    python scripts/data_report_stats.py --raw-dir data/raw/KuaiSAR_v2 \
        --processed-dir data/processed --output reports/data_processing_stats.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
from sklearn.metrics import roc_auc_score

from kuaisar_xtr.prepare import _hashed

THRESHOLD_MS = 1_800_000
TZ = "Asia/Shanghai"


def q(con, sql, params=None):
    return con.execute(sql, params or []).fetchall()


def one(con, sql, params=None):
    return con.execute(sql, params or []).fetchone()


def quantiles(con, expr, table, where="TRUE", qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)):
    values = one(con, f"SELECT quantile_cont({expr}, {list(qs)}) FROM {table} WHERE {where}")[0]
    return {str(k): (round(float(v), 3) if v is not None else None) for k, v in zip(qs, values)}


def auc(y, s):
    a = roc_auc_score(y, s)
    return round(float(max(a, 1 - a)), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", default="data/raw/KuaiSAR_v2")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--output", default="reports/data_processing_stats.json")
    parser.add_argument("--sample-rows", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    raw, out = Path(args.raw_dir), Path(args.processed_dir)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    con = duckdb.connect()
    con.execute("PRAGMA threads=16")
    con.execute(f"SET TimeZone='{TZ}'")
    con.execute(f"CREATE VIEW rec AS SELECT * FROM read_csv_auto('{raw / 'rec_inter.csv'}')")
    con.execute(f"CREATE VIEW src AS SELECT * FROM read_csv_auto('{raw / 'src_inter.csv'}')")
    con.execute(f"CREATE VIEW users AS SELECT * FROM read_csv_auto('{raw / 'user_features.csv'}')")
    con.execute(f"CREATE VIEW items AS SELECT * FROM read_csv_auto('{raw / 'item_features.csv'}')")
    con.execute(f"CREATE VIEW orig AS SELECT *, filename AS f FROM read_parquet('{out / 'original' / '*.parquet'}', filename=true)")
    con.execute(f"CREATE VIEW rec_events AS SELECT * FROM read_parquet('{out / 'events' / 'rec_events.parquet'}')")
    con.execute(f"CREATE VIEW search_events AS SELECT * FROM read_parquet('{out / 'events' / 'search_events.parquet'}')")
    stats: dict = {"manifest_version": manifest["version"]}

    # ---------------------------------------------------------------- raw data
    r = {}
    r["rec_rows"], r["rec_users"], r["rec_items"] = map(int, one(con, "SELECT count(*), count(DISTINCT user_id), count(DISTINCT item_id) FROM rec"))
    tmin, tmax = one(con, "SELECT min(time), max(time) FROM rec")
    r["rec_time_range_utc8"] = [str(tmin), str(tmax)]
    r["rec_duplicate_user_item_timestamp"] = int(one(con, "SELECT count(*) - count(DISTINCT (user_id, item_id, timestamp)) FROM rec")[0])
    r["rec_time_equals_timestamp_utc8"] = bool(one(con, "SELECT bool_and(epoch(time) = floor(timestamp / 1000) + 8 * 3600) FROM rec")[0])
    r["rec_rates"] = {c: round(float(v), 6) for c, v in zip(
        ["click", "like", "follow", "forward", "search", "search_photo_related"],
        one(con, 'SELECT avg((click>0)::INT), avg(("like">0)::INT), avg((follow>0)::INT), avg((forward>0)::INT), avg((search>0)::INT), avg((search_photo_related>0)::INT) FROM rec'))}
    r["rec_positives"] = {c: int(v) for c, v in zip(
        ["click", "like", "follow", "forward", "search"],
        one(con, 'SELECT sum((click>0)::INT), sum(("like">0)::INT), sum((follow>0)::INT), sum((forward>0)::INT), sum((search>0)::INT) FROM rec'))}
    r["actions_with_click0_share"] = {c: round(float(v), 4) for c, v in zip(
        ["like", "follow", "forward", "search"],
        one(con, 'SELECT avg((click=0)::INT) FILTER (WHERE "like">0), avg((click=0)::INT) FILTER (WHERE follow>0), avg((click=0)::INT) FILTER (WHERE forward>0), avg((click=0)::INT) FILTER (WHERE search>0) FROM rec'))}
    r["src_rows"], r["src_users"], r["src_sessions"] = map(int, one(con, "SELECT count(*), count(DISTINCT user_id), count(DISTINCT (user_id, search_session_id)) FROM src"))
    r["src_items_distinct_nonzero"] = int(one(con, "SELECT count(DISTINCT item_id) FROM src WHERE item_id <> 0")[0])
    r["src_only_items"] = int(one(con, "SELECT count(*) FROM (SELECT DISTINCT item_id FROM src WHERE item_id <> 0 EXCEPT SELECT DISTINCT item_id FROM rec)")[0])
    r["src_item_id_zero_by_type"] = {t: int(n) for t, n in q(con, "SELECT item_type, count(*) FROM src WHERE item_id = 0 GROUP BY 1 ORDER BY 2 DESC")}
    r["src_session_timestamp_constant_within_session"] = int(one(con, "SELECT count(*) FROM (SELECT 1 FROM src GROUP BY user_id, search_session_id HAVING count(DISTINCT search_session_timestamp) > 1)")[0]) == 0
    r["users_rec_only"] = int(one(con, "SELECT count(*) FROM (SELECT DISTINCT user_id FROM rec EXCEPT SELECT DISTINCT user_id FROM src)")[0])
    r["users_src_only"] = int(one(con, "SELECT count(*) FROM (SELECT DISTINCT user_id FROM src EXCEPT SELECT DISTINCT user_id FROM rec)")[0])
    r["user_features_rows"] = int(one(con, "SELECT count(*) FROM users")[0])
    r["rec_users_without_user_features"] = int(one(con, "SELECT count(*) FROM (SELECT DISTINCT user_id FROM rec EXCEPT SELECT user_id FROM users)")[0])
    r["item_features_rows"], r["item_features_distinct_items"] = map(int, one(con, "SELECT count(*), count(DISTINCT item_id) FROM items"))
    r["rec_items_without_item_features"] = int(one(con, "SELECT count(*) FROM (SELECT DISTINCT item_id FROM rec EXCEPT SELECT item_id FROM items)")[0])
    stats["raw"] = r

    # ------------------------------------------- recommendation blocks / sessions
    con.execute("CREATE TABLE blocks AS SELECT user_id, CAST(timestamp AS BIGINT) ts, count(*) k FROM rec GROUP BY 1, 2")
    con.execute("CREATE TABLE sessions AS SELECT user_id, search_session_id, search_session_source src, min(CAST(search_session_timestamp AS BIGINT)) ts, count(*) n_results, sum((click_cnt>0)::INT) n_clicked FROM src GROUP BY 1, 2, 3")
    b = {"blocks": int(one(con, "SELECT count(*) FROM blocks")[0])}
    b["block_size_share"] = {str(int(k)): round(float(v), 4) for k, v in q(con, "SELECT least(k, 8), count(*) / sum(count(*)) OVER () FROM blocks GROUP BY 1 ORDER BY 1")}
    b["block_size_max"] = int(one(con, "SELECT max(k) FROM blocks")[0])
    con.execute("CREATE TABLE block_gaps AS SELECT ts - lag(ts) OVER (PARTITION BY user_id ORDER BY ts) gap FROM blocks")
    b["gap_to_previous_block_ms"] = quantiles(con, "gap", "block_gaps", "gap IS NOT NULL", (0.001, 0.01, 0.1, 0.5, 0.9))
    b["gap_lt_1s_share"], b["gap_lt_5s_share"] = (round(float(v), 6) for v in one(con, "SELECT avg((gap<1000)::INT), avg((gap<5000)::INT) FROM block_gaps WHERE gap IS NOT NULL"))
    s = {"sessions": int(one(con, "SELECT count(*) FROM sessions")[0])}
    s["sessions_per_user_mean"] = round(s["sessions"] / r["src_users"], 2)
    s["results_per_session"] = quantiles(con, "n_results", "sessions", qs=(0.5, 0.9, 0.99, 1.0))
    s["clicked_results_per_session_share"] = {str(int(k)): round(float(v), 4) for k, v in q(con, "SELECT least(n_clicked, 3), count(*) / sum(count(*)) OVER () FROM sessions GROUP BY 1 ORDER BY 1")}
    s["source_sessions"] = {k: int(v) for k, v in q(con, "SELECT src, count(*) FROM sessions GROUP BY 1 ORDER BY 2 DESC")}
    s["result_type_rows"] = {k: int(v) for k, v in q(con, "SELECT item_type, count(*) FROM src GROUP BY 1 ORDER BY 2 DESC")}
    kw = one(con, "WITH k AS (SELECT any_value(keyword) kw FROM search_events GROUP BY user_id, search_session_id) SELECT quantile_cont(len(kw), [0.5, 0.9]), (SELECT count(DISTINCT t) FROM (SELECT unnest(kw) t FROM k)) FROM k")
    s["keyword_tokens_per_session"] = {"0.5": kw[0][0], "0.9": kw[0][1]}
    s["keyword_distinct_tokens"] = int(kw[1])
    # Link between rec-side "search" flag and src_inter sessions.
    con.execute("CREATE TABLE rs AS SELECT user_id, CAST(timestamp AS BIGINT) ts FROM rec WHERE search > 0")
    con.execute("CREATE TABLE ss_ts AS SELECT user_id, ts FROM sessions")
    con.execute("CREATE TABLE rs_next AS SELECT rs.user_id, ss_ts.ts - rs.ts d FROM rs ASOF LEFT JOIN ss_ts ON rs.user_id = ss_ts.user_id AND ss_ts.ts >= rs.ts")
    con.execute("CREATE TABLE ss_prev AS SELECT ss_ts.ts - rs.ts d FROM ss_ts ASOF LEFT JOIN rs ON rs.user_id = ss_ts.user_id AND rs.ts <= ss_ts.ts")
    s["rec_search_flag_followed_by_session_within"] = {f"{m}m": round(float(one(con, f"SELECT avg(coalesce(d <= {m * 60000}, false)::INT) FROM rs_next")[0]), 4) for m in (2, 10, 30)}
    s["sessions_preceded_by_rec_search_flag_within"] = {f"{m}m": round(float(one(con, f"SELECT avg(coalesce(d <= {m * 60000}, false)::INT) FROM ss_prev")[0]), 4) for m in (2, 10, 30)}
    stats["activity"] = {"recommendation_blocks": b, "search_sessions": s}

    # ------------------------------------------------------ observation window
    con.execute("CREATE TABLE act AS SELECT user_id, ts FROM blocks UNION ALL SELECT user_id, ts FROM sessions")
    con.execute("CREATE TABLE ulast AS SELECT user_id, min(ts) first_ts, max(ts) last_ts FROM act GROUP BY 1")
    daily = q(con, """
        WITH d AS (SELECT CAST(make_timestamp(ts * 1000) AS DATE) d, count(DISTINCT user_id) au FROM act GROUP BY 1),
        l AS (SELECT CAST(make_timestamp(last_ts * 1000) AS DATE) d, count(*) n FROM ulast GROUP BY 1),
        f AS (SELECT CAST(make_timestamp(first_ts * 1000) AS DATE) d, count(*) n FROM ulast GROUP BY 1)
        SELECT d.d, d.au, coalesce(l.n, 0), coalesce(f.n, 0) FROM d LEFT JOIN l USING (d) LEFT JOIN f USING (d) ORDER BY 1""")
    stats["observation"] = {
        "daily": [{"date": str(d), "active_users": int(a), "users_last_seen": int(l), "users_first_seen": int(f)} for d, a, l, f in daily],
        "users_last_seen_2023_05_27_28": int(one(con, "SELECT count(*) FROM ulast WHERE CAST(make_timestamp(last_ts*1000) AS DATE) BETWEEN DATE '2023-05-27' AND DATE '2023-05-28'")[0]),
        "users_first_seen_after_2023_05_29": int(one(con, "SELECT count(*) FROM ulast WHERE CAST(make_timestamp(first_ts*1000) AS DATE) > DATE '2023-05-29'")[0]),
        "note": "dates are UTC+8 calendar days; activity = recommendation blocks and search sessions",
    }

    # ------------------------------------------------------------ labels / split
    stats["labels"] = manifest["stats"]
    stats["end_definition"] = manifest["end_definition"]
    stats["split"] = manifest["split"]
    split_rows = q(con, """
        SELECT regexp_extract(f, '(train|valid|test)\\.parquet', 1) s, count(*), count(DISTINCT user_id),
               min(event_ts), max(event_ts) FROM orig GROUP BY 1""")
    stats["split_detail"] = {sp: {"rows": int(n), "users": int(u),
                                  "first_event_ts": int(a), "last_event_ts": int(z)} for sp, n, u, a, z in split_rows}
    stats["end_by_observation_end_per_split"] = {
        sp: int(n) for sp, n in q(con, f"""
            WITH lab AS (SELECT b.user_id, b.ts, b.k, a.ts nts FROM blocks b ASOF LEFT JOIN act a ON b.user_id = a.user_id AND a.ts > b.ts)
            SELECT CASE WHEN ts < (SELECT min(event_ts) FROM orig WHERE f LIKE '%valid.parquet') THEN 'train'
                        WHEN ts < (SELECT min(event_ts) FROM orig WHERE f LIKE '%test.parquet') THEN 'valid' ELSE 'test' END,
                   sum(k) FROM lab WHERE nts IS NULL AND {manifest['end_definition']['observation_end_ts']} - ts > {THRESHOLD_MS} GROUP BY 1""")}
    sampled = {}
    for task in manifest["tasks"]:
        n, pos = one(con, f"SELECT count(*), sum(\"{task}\") FROM read_parquet('{out / 'sampled_1_10' / task / 'train.parquet'}')")
        sampled[task] = {"rows": int(n), "positive": int(pos), "negative_per_positive": round((n - pos) / pos, 3)}
    stats["sampled_1_10_train"] = sampled
    stats["lightgcn_graph_edges"] = {a: v["edges"] for a, v in manifest["lightgcn_graphs"]["actions"].items()}
    stats["end_original_negative_per_positive_train"] = round(
        (manifest["stats"]["end_30m"]["train"]["rows"] - manifest["stats"]["end_30m"]["train"]["positive"])
        / manifest["stats"]["end_30m"]["train"]["positive"], 3)

    # ------------------------------------------------------- categorical coding
    # Hash-bucket collisions of the categorical features, using the exact
    # expression of the preparation code over the raw value sets it encodes.
    coding = {}
    sources = {c: "users" for c in ["onehot_feat1", "onehot_feat2", "search_active_level", "rec_active_level"]}
    sources |= {c: "items" for c in ["first_level_category_name_en", "second_level_category_name_en", "item_type", "upload_type"]}
    for col, table in sources.items():
        buckets = manifest["vocab_sizes"][col]
        raw_n, code_n = one(con, f"SELECT count(DISTINCT {col}), count(DISTINCT {_hashed(col, buckets)}) FILTER (WHERE {col} IS NOT NULL) FROM {table}")
        coding[col] = {"raw_distinct": int(raw_n), "buckets": buckets, "distinct_codes": int(code_n), "collisions": int(raw_n - code_n)}
    stats["categorical_coding"] = coding
    stats["vocab_sizes"] = manifest["vocab_sizes"]
    stats["events"] = {k: manifest["events"][k] for k in ("vocab_sizes", "search_source_codes", "search_item_type_codes")}
    stats["events"]["rows"] = {"rec": manifest["events"]["rec"]["rows"], "search": manifest["events"]["search"]["rows"]}

    # ----------------------------------------------- history available per row
    rng = np.random.default_rng(args.seed)
    rows = con.execute("SELECT user_id, event_ts, f LIKE '%test.parquet' is_test, f LIKE '%train.parquet' is_train FROM orig WHERE end_30m IS NOT NULL").fetchnumpy()
    pick = rng.choice(len(rows["user_id"]), size=min(args.sample_rows, len(rows["user_id"])), replace=False)
    users, ts = rows["user_id"][pick], rows["event_ts"][pick]
    is_train, is_test = rows["is_train"][pick], rows["is_test"][pick]
    rec_ts = con.execute("SELECT event_ts FROM rec_events").fetchnumpy()["event_ts"]
    off = con.execute(f"SELECT rec_start, rec_end FROM read_parquet('{out / 'events' / 'user_offsets.parquet'}') ORDER BY user_id").fetchnumpy()
    sess = con.execute("SELECT user_id, min(session_ts) ts FROM search_events GROUP BY user_id, search_session_id ORDER BY user_id, ts").fetchnumpy()
    s_start = np.searchsorted(sess["user_id"], np.arange(1, len(off["rec_start"]) + 1), "left")
    s_end = np.searchsorted(sess["user_id"], np.arange(1, len(off["rec_start"]) + 1), "right")
    prior_rec = np.empty(len(users), dtype=np.int64)
    prior_sess = np.empty(len(users), dtype=np.int64)
    span = {("rec", n): [] for n in (20, 50, 100)} | {("search", n): [] for n in (10, 20)}
    for i, (u, t) in enumerate(zip(users, ts)):
        a, z = off["rec_start"][u - 1], off["rec_end"][u - 1]
        e = a + np.searchsorted(rec_ts[a:z], t, "left")
        prior_rec[i] = e - a
        for n in (20, 50, 100):
            if e - a >= n:
                span[("rec", n)].append((t - rec_ts[e - n]) / 60000)
        a2, z2 = s_start[u - 1], s_end[u - 1]
        e2 = a2 + np.searchsorted(sess["ts"][a2:z2], t, "left")
        prior_sess[i] = e2 - a2
        for n in (10, 20):
            if e2 - a2 >= n:
                span[("search", n)].append((t - sess["ts"][e2 - n]) / 3_600_000)

    def dist(x, mask):
        x = x[mask]
        return {"median": float(np.median(x)), "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)),
                "ge50": round(float((x >= 50).mean()), 4), "ge10": round(float((x >= 10).mean()), 4),
                "ge20": round(float((x >= 20).mean()), 4), "zero": round(float((x == 0).mean()), 4)}

    stats["history_per_row"] = {
        "sample_rows": int(len(users)), "seed": args.seed,
        "prior_rec_events": {"train": dist(prior_rec, is_train), "test": dist(prior_rec, is_test)},
        "prior_search_sessions": {"train": dist(prior_sess, is_train), "test": dist(prior_sess, is_test)},
        "last_n_span": {f"{d}_{n}": {"unit": "minutes" if d == "rec" else "hours",
                                     "q25_q50_q75": [round(float(v), 1) for v in np.percentile(vals, [25, 50, 75])],
                                     "full_length_share": round(len(vals) / len(users), 4)}
                        for (d, n), vals in span.items()},
    }

    # ------------------------------------------- previous-block outcome leakage
    con.execute("CREATE TABLE bplay AS SELECT user_id, event_ts ts, sum(coalesce(playing_time, 0)) play, max(\"like\") lk FROM rec_events GROUP BY 1, 2")
    con.execute("CREATE TABLE ylab AS SELECT user_id, event_ts ts, any_value(end_30m) y FROM orig WHERE end_30m IS NOT NULL GROUP BY 1, 2")
    d = con.execute("""
        WITH p AS (SELECT user_id, ts, play, lk, lead(ts) OVER (PARTITION BY user_id ORDER BY ts) nts FROM bplay)
        SELECT y.y, (y.ts - p.ts)::DOUBLE gap, p.play, least(p.play, y.ts - p.ts) capped, p.lk
        FROM ylab y JOIN p ON p.user_id = y.user_id AND p.nts = y.ts""").fetchnumpy()
    stats["previous_block_outcome_leakage"] = {
        "blocks": int(len(d["y"])),
        "watch_extends_past_T_share": round(float((d["play"] > d["gap"]).mean()), 4),
        "auc_play_as_stored": auc(d["y"], d["play"]),
        "auc_play_capped_at_T": auc(d["y"], d["capped"]),
        "auc_like": auc(d["y"], d["lk"]),
        "auc_gap_previous_block_to_T": auc(d["y"], d["gap"]),
        "note": "single-feature AUC on block-level end_30m, max(AUC, 1-AUC)",
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(stats, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
