from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ExperimentConfig:
    model: str
    task: str
    regime: str = "original"
    data_dir: str = "data/processed"
    output_dir: str = "runs"
    seed: int = 42
    batch_size: int = 4096
    epochs: int = 10
    patience: int = 3
    learning_rate: float = 1e-3
    weight_decay: float = 1e-6
    embedding_dim: int = 32
    hidden_dims: tuple[int, ...] = (256, 128)
    rec_history_length: int = 50
    search_history_length: int = 10
    num_time_buckets: int = 65
    dien_auxiliary_loss_weight: float = 1.0
    wide_cross_bucket_size: int = 1_000_003
    num_workers: int = 2
    device: str = "auto"
    max_train_steps: int | None = None
    eval_steps: int | None = None
    # MEDA (arXiv 2407.01607): re-initialize every embedding table and its
    # optimizer state at the start of each epoch after the first.
    reset_embeddings_each_epoch: bool = False

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        if "hidden_dims" in payload:
            payload["hidden_dims"] = tuple(payload["hidden_dims"])
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["hidden_dims"] = list(self.hidden_dims)
        return result
