from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .common import FieldEmbedding


class CrossLayer(nn.Module):
    """Full-rank CrossNetV2 layer: x_l + x_0 * (W_l x_l + b_l)."""

    def __init__(self, width: int):
        super().__init__()
        self.projection = nn.Linear(width, width)

    def forward(self, x0: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        return current + x0 * self.projection(current)


class DCNv2(nn.Module):
    """Parallel DCNv2 with a full-rank CrossNetV2 and DNN branch."""

    def __init__(self, vocab_sizes: Sequence[int], dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        self.embedding = FieldEmbedding(vocab_sizes, dim)
        width = len(vocab_sizes) * dim
        self.cross_layers = nn.ModuleList([CrossLayer(width) for _ in range(3)])

        deep_dims = tuple(hidden_dims) or (128,)
        deep_layers: list[nn.Module] = []
        deep_width = width
        for hidden_dim in deep_dims:
            deep_layers.extend(
                [
                    nn.Linear(deep_width, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                ]
            )
            deep_width = hidden_dim
        self.deep = nn.Sequential(*deep_layers)
        self.output = nn.Linear(width + deep_width, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        x0 = self.embedding(values).flatten(1)
        crossed = x0
        for layer in self.cross_layers:
            crossed = layer(x0, crossed)
        deep = self.deep(x0)
        return self.output(torch.cat([crossed, deep], dim=1)).squeeze(1)


__all__ = ["CrossLayer", "DCNv2"]
