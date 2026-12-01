from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .common import FieldEmbedding


class DeepFM(nn.Module):
    """DeepFM with shared embeddings for FM and the deep component."""

    def __init__(self, vocab_sizes: Sequence[int], dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        self.embedding = FieldEmbedding(vocab_sizes, dim)
        self.linear = FieldEmbedding(vocab_sizes, 1)
        self.linear_bias = nn.Parameter(torch.zeros(1))

        layers: list[nn.Module] = []
        input_dim = len(vocab_sizes) * dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(input_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                ]
            )
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.deep = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        embeddings = self.embedding(values)
        first_order = self.linear(values).sum(dim=(1, 2)) + self.linear_bias
        summed = embeddings.sum(dim=1)
        second_order = 0.5 * (
            summed.square() - embeddings.square().sum(dim=1)
        ).sum(dim=1)
        deep_logit = self.deep(embeddings.flatten(1)).squeeze(1)
        return first_order + second_order + deep_logit


__all__ = ["DeepFM"]
