"""Backward-compatible exports for the six experiment baselines."""

from .model import (
    DCNv2,
    DeepFM,
    DIEN,
    DIENInput,
    DIN,
    DINInput,
    FieldEmbedding,
    HyFormer,
    MODEL_REGISTRY,
    ModelInput,
    PCVRHyFormer,
    WideDeep,
    build_model,
)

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
