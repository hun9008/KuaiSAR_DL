from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from torch import nn

from .common import FieldEmbedding
from .dcnv2 import DCNv2
from .deepfm import DeepFM
from .dien import DIEN, DIENInput
from .din import DIN, DINInput
from .hyformer import ModelInput, PCVRHyFormer
from .wide_deep import WideDeep

HyFormer = PCVRHyFormer

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "wide_deep": WideDeep,
    "deepfm": DeepFM,
    "dcnv2": DCNv2,
    "din": DIN,
    "dien": DIEN,
    "hyformer": HyFormer,
}


def build_model(
    name: str,
    vocab_sizes: Sequence[int],
    dim: int,
    hidden_dims: Sequence[int],
    *,
    feature_names: Sequence[str] | None = None,
    wide_cross_bucket_size: int = 1_000_003,
    hyformer_kwargs: Mapping[str, Any] | None = None,
    history_kwargs: Mapping[str, Any] | None = None,
) -> nn.Module:
    try:
        model_class = MODEL_REGISTRY[name.lower()]
    except KeyError as exc:
        raise ValueError(
            f"Unknown model {name}; choose from {sorted(MODEL_REGISTRY)}"
        ) from exc
    if model_class is HyFormer:
        if hyformer_kwargs is None:
            raise ValueError("HyFormer requires sequence schema via hyformer_kwargs")
        return model_class(**dict(hyformer_kwargs))
    if model_class in {DIN, DIEN}:
        if history_kwargs is None:
            raise ValueError(
                f"{model_class.__name__} requires history schema via history_kwargs"
            )
        return model_class(**dict(history_kwargs))
    if model_class is WideDeep:
        return model_class(
            vocab_sizes,
            dim,
            hidden_dims,
            feature_names=feature_names,
            cross_bucket_size=wide_cross_bucket_size,
        )
    return model_class(vocab_sizes, dim, hidden_dims)


__all__ = [
    "DCNv2",
    "DeepFM",
    "DIEN",
    "DIENInput",
    "DIN",
    "DINInput",
    "FieldEmbedding",
    "HyFormer",
    "MODEL_REGISTRY",
    "ModelInput",
    "PCVRHyFormer",
    "WideDeep",
    "build_model",
]
