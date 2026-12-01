from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import nn

from .common import FieldEmbedding


class DINInput(NamedTuple):
    context_features: torch.Tensor
    target_features: torch.Tensor
    history_features: torch.Tensor
    history_lengths: torch.Tensor


def _sequence_mask(lengths: torch.Tensor, max_length: int) -> torch.Tensor:
    positions = torch.arange(max_length, device=lengths.device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)


class _DINHistoryEmbedding(nn.Module):
    """Embedding tables shared only between DIN target and behavior history."""

    def __init__(self, vocab_sizes: Sequence[int], dim: int):
        super().__init__()
        self.tables = nn.ModuleList(
            [nn.Embedding(vocab, dim, padding_idx=0) for vocab in vocab_sizes]
        )
        for table in self.tables:
            nn.init.xavier_uniform_(table.weight[1:])
        self.output_dim = len(vocab_sizes) * dim

    def target(self, values: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [table(values[:, index]) for index, table in enumerate(self.tables)],
            dim=-1,
        )

    def history(self, values: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                table(values[:, :, index])
                for index, table in enumerate(self.tables)
            ],
            dim=-1,
        )


class _DINLocalActivationUnit(nn.Module):
    """Designated DIN attention: [q,k,q-k,q*k] and scaled masked softmax."""

    def __init__(self, model_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        input_dim = model_dim * 4
        layers: list[nn.Module] = []
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(input_dim, hidden_dim), nn.Sigmoid()])
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.network = nn.Sequential(*layers)
        self.scale = model_dim**0.5

    def forward(
        self, target: torch.Tensor, history: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        query = target.unsqueeze(1).expand(-1, history.size(1), -1)
        interactions = torch.cat(
            [query, history, query - history, query * history], dim=-1
        )
        scores = self.network(interactions).squeeze(-1) / self.scale
        scores = scores.masked_fill(~mask, -torch.inf)
        weights = torch.softmax(scores, dim=-1)
        # Avoid NaN for users with no preceding behavior.
        weights = torch.where(mask.any(dim=1, keepdim=True), weights, 0.0)
        return torch.bmm(weights.unsqueeze(1), history).squeeze(1)


class _DINDice(nn.Module):
    """DIN data-adaptive activation."""

    def __init__(self, features: int, eps: float = 1e-8):
        super().__init__()
        self.norm = nn.BatchNorm1d(features, eps=eps)
        self.alpha = nn.Parameter(torch.zeros(features))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        shape = values.shape
        flat = values.reshape(-1, shape[-1])
        probability = torch.sigmoid(self.norm(flat)).view(shape)
        return probability * values + (1.0 - probability) * self.alpha * values


class _DINPredictionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Sequence[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = [nn.BatchNorm1d(input_dim)]
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(input_dim, hidden_dim),
                    _DINDice(hidden_dim),
                    nn.Dropout(dropout),
                ]
            )
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class DIN(nn.Module):
    """Full DIN path adapted to KuaiSAR categorical target/history fields."""

    def __init__(
        self,
        context_vocab_sizes: Sequence[int],
        target_vocab_sizes: Sequence[int],
        dim: int,
        hidden_dims: Sequence[int] = (80, 40),
        attention_hidden_dims: Sequence[int] = (80, 40),
        dropout: float = 0.0,
    ):
        super().__init__()
        self.context_embedding = FieldEmbedding(context_vocab_sizes, dim)
        self.history_embedding = _DINHistoryEmbedding(target_vocab_sizes, dim)
        model_dim = self.history_embedding.output_dim
        self.local_activation = _DINLocalActivationUnit(
            model_dim, attention_hidden_dims
        )
        self.interest_norm = nn.BatchNorm1d(model_dim)
        self.interest_projection = nn.Linear(model_dim, model_dim)
        prediction_dim = len(context_vocab_sizes) * dim + model_dim * 3
        self.prediction = _DINPredictionHead(
            prediction_dim, hidden_dims, dropout
        )

    def forward(self, inputs: DINInput) -> torch.Tensor:
        context = self.context_embedding(inputs.context_features).flatten(1)
        target = self.history_embedding.target(inputs.target_features)
        history = self.history_embedding.history(inputs.history_features)
        mask = _sequence_mask(inputs.history_lengths, history.size(1))
        interest = self.local_activation(target, history, mask)
        interest = self.interest_projection(self.interest_norm(interest))
        prediction_input = torch.cat(
            [context, interest, target, interest * target], dim=-1
        )
        return self.prediction(prediction_input).squeeze(-1)


__all__ = ["DIN", "DINInput"]
