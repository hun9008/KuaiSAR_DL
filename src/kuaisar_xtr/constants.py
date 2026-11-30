from __future__ import annotations

ACTION_TASKS = ("like", "search", "follow", "forward")
END_TASK = "end_30m"
TASKS = {**{task: task for task in ACTION_TASKS}, END_TASK: END_TASK}

# END is predicted with sequence baselines, so only action tasks get a graph.
GRAPH_ACTION_FOR_TASK = {task: task for task in ACTION_TASKS}
END_THRESHOLD_SECONDS = 1_800

# Non-feature column carrying the exposure time (ms) used to cut user histories.
EVENT_TS_COLUMN = "event_ts"

# Post-interaction signals (playing_time, duration_ms) are intentionally excluded:
# they are unavailable before an impression and would leak behavior labels.
CATEGORICAL_FEATURES = [
    "user_id", "item_id", "onehot_feat1", "onehot_feat2", "search_active_level",
    "rec_active_level", "first_level_category_name_en", "second_level_category_name_en",
    "item_type", "upload_type", "event_hour", "event_dow",
]

DEFAULT_HASH_BUCKETS = {
    "user_id": 1_000_003, "item_id": 2_000_003,
    "first_level_category_name_en": 257, "second_level_category_name_en": 2_003,
    "item_type": 17, "upload_type": 67, "onehot_feat1": 67, "onehot_feat2": 67,
    "search_active_level": 67, "rec_active_level": 67, "event_hour": 25, "event_dow": 8,
}
