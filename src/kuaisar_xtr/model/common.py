from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class FieldEmbedding(nn.Module):
    """Independent categorical embedding table for each feature field."""

    def __init__(self, vocab_sizes: Sequence[int], dim: int):
        super().__init__()
        self.tables = nn.ModuleList(
            [nn.Embedding(vocab_size, dim, padding_idx=0) for vocab_size in vocab_sizes]
        )
        for table in self.tables:
            nn.init.xavier_uniform_(table.weight[1:])

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [table(values[:, index]) for index, table in enumerate(self.tables)],
            dim=1,
        )


__all__ = ["FieldEmbedding"]
