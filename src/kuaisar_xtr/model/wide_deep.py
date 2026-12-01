from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .common import FieldEmbedding


class WideDeep(nn.Module):
    """Wide & Deep with raw linear terms and KuaiSAR crossed wide features."""

    DEFAULT_CROSSES = (
        ("user_id", "item_id"),
        ("rec_active_level", "item_type"),
        ("search_active_level", "item_type"),
        ("first_level_category_name_en", "second_level_category_name_en"),
        ("item_type", "upload_type"),
        ("event_hour", "rec_active_level"),
    )

    def __init__(
        self,
        vocab_sizes: Sequence[int],
        dim: int,
        hidden_dims: Sequence[int],
        feature_names: Sequence[str] | None = None,
        cross_bucket_size: int = 1_000_003,
    ):
        super().__init__()
        if cross_bucket_size <= 0:
            raise ValueError("cross_bucket_size must be positive")
        self.wide = FieldEmbedding(vocab_sizes, 1)
        self.wide_bias = nn.Parameter(torch.zeros(()))
        self.deep_embedding = FieldEmbedding(vocab_sizes, dim)
        feature_names = tuple(feature_names or ())
        feature_index = {name: index for index, name in enumerate(feature_names)}
        self.cross_indices = tuple(
            (feature_index[left], feature_index[right])
            for left, right in self.DEFAULT_CROSSES
            if left in feature_index and right in feature_index
        )
        self.cross_bucket_size = int(cross_bucket_size)
        self.cross_embeddings = nn.ModuleList(
            [nn.Embedding(self.cross_bucket_size, 1) for _ in self.cross_indices]
        )
        for embedding in self.cross_embeddings:
            nn.init.zeros_(embedding.weight)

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
        wide_logit = self.wide(values).sum(dim=(1, 2)) + self.wide_bias
        for (left, right), embedding in zip(
            self.cross_indices, self.cross_embeddings
        ):
            # Feature hashing keeps user_id x item_id bounded.  The constants
            # make the mapping deterministic without Python's salted hash().
            # Mix both fields before reducing to the bounded hash table.  Do
            # not multiply either field by ``cross_bucket_size``: that term
            # would disappear modulo the bucket size.
            mixed = torch.bitwise_xor(
                values[:, left] * 1_000_003,
                values[:, right] * 97,
            )
            cross_id = torch.remainder(mixed, self.cross_bucket_size)
            wide_logit = wide_logit + embedding(cross_id).squeeze(-1)
        deep_input = self.deep_embedding(values).flatten(1)
        deep_logit = self.deep(deep_input).squeeze(1)
        return wide_logit + deep_logit


__all__ = ["WideDeep"]
