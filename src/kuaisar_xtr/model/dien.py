from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .common import FieldEmbedding


class DIENInput(NamedTuple):
    context_features: torch.Tensor
    target_features: torch.Tensor
    history_features: torch.Tensor
    history_lengths: torch.Tensor
    negative_history_features: torch.Tensor | None = None


def _sequence_mask(lengths: torch.Tensor, max_length: int) -> torch.Tensor:
    positions = torch.arange(max_length, device=lengths.device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)


class _DIENHistoryEmbedding(nn.Module):
    """Embedding tables shared only inside DIEN target/history paths."""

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


class _DIENAttention(nn.Module):
    """DIEN query projection plus DIN local activation and masked softmax."""

    def __init__(self, model_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        self.query_projection = nn.Linear(model_dim, model_dim)
        self.query_activation = nn.PReLU(model_dim)
        layers: list[nn.Module] = []
        input_dim = model_dim * 4
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(input_dim, hidden_dim), nn.Sigmoid()])
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.local_activation = nn.Sequential(*layers)

    def forward(
        self, target: torch.Tensor, states: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        target = self.query_activation(self.query_projection(target))
        query = target.unsqueeze(1).expand(-1, states.size(1), -1)
        interactions = torch.cat(
            [query, states, query - states, query * states], dim=-1
        )
        scores = self.local_activation(interactions).squeeze(-1)
        scores = scores.masked_fill(~mask, -torch.inf)
        weights = torch.softmax(scores, dim=-1)
        return torch.where(mask.any(dim=1, keepdim=True), weights, 0.0)


class AUGRUCell(nn.Module):
    """Exact gate convention of the designated TensorFlow VecAttGRUCell."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.gates = nn.Linear(input_size + hidden_size, hidden_size * 2)
        self.candidate = nn.Linear(input_size + hidden_size, hidden_size)
        nn.init.ones_(self.gates.bias)
        nn.init.zeros_(self.candidate.bias)

    def forward(
        self, values: torch.Tensor, state: torch.Tensor, attention: torch.Tensor
    ) -> torch.Tensor:
        reset, retention = torch.sigmoid(
            self.gates(torch.cat([values, state], dim=-1))
        ).chunk(2, dim=-1)
        candidate = torch.tanh(
            self.candidate(torch.cat([values, reset * state], dim=-1))
        )
        retention = (1.0 - attention.unsqueeze(-1)) * retention
        return retention * state + (1.0 - retention) * candidate


class _DIENDice(nn.Module):
    def __init__(self, features: int, eps: float = 1e-8):
        super().__init__()
        self.norm = nn.BatchNorm1d(features, eps=eps)
        self.alpha = nn.Parameter(torch.zeros(features))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        shape = values.shape
        flat = values.reshape(-1, shape[-1])
        probability = torch.sigmoid(self.norm(flat)).view(shape)
        return probability * values + (1.0 - probability) * self.alpha * values


class _DIENPredictionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Sequence[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = [nn.BatchNorm1d(input_dim)]
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(input_dim, hidden_dim),
                    _DIENDice(hidden_dim),
                    nn.Dropout(dropout),
                ]
            )
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class _DIENAuxiliaryNetwork(nn.Module):
    """Reference BN-sigmoid-sigmoid two-class next-behavior network."""

    def __init__(self, input_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        layers: list[nn.Module] = [nn.BatchNorm1d(input_dim)]
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(input_dim, hidden_dim), nn.Sigmoid()])
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class DIEN(nn.Module):
    """Full DIEN interest extraction, evolution, and auxiliary objective."""

    def __init__(
        self,
        context_vocab_sizes: Sequence[int],
        target_vocab_sizes: Sequence[int],
        dim: int,
        hidden_dims: Sequence[int] = (200, 80),
        attention_hidden_dims: Sequence[int] = (80, 40),
        auxiliary_hidden_dims: Sequence[int] = (100, 50),
        auxiliary_loss_weight: float = 1.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.context_embedding = FieldEmbedding(context_vocab_sizes, dim)
        self.history_embedding = _DIENHistoryEmbedding(target_vocab_sizes, dim)
        model_dim = self.history_embedding.output_dim
        self.interest_extractor = nn.GRU(model_dim, model_dim, batch_first=True)
        self.attention = _DIENAttention(model_dim, attention_hidden_dims)
        self.interest_evolution = AUGRUCell(model_dim, model_dim)
        prediction_dim = len(context_vocab_sizes) * dim + model_dim * 4
        self.prediction = _DIENPredictionHead(
            prediction_dim, hidden_dims, dropout
        )
        self.auxiliary_network = _DIENAuxiliaryNetwork(
            model_dim * 2, auxiliary_hidden_dims
        )
        self.auxiliary_loss_weight = float(auxiliary_loss_weight)

    def _interest_states(
        self, history: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        packed = pack_padded_sequence(
            history,
            lengths.clamp(min=1).cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_states, _ = self.interest_extractor(packed)
        states, _ = pad_packed_sequence(
            packed_states, batch_first=True, total_length=history.size(1)
        )
        mask = _sequence_mask(lengths, history.size(1)).unsqueeze(-1)
        return states * mask

    def _representations(
        self, inputs: DIENInput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        target = self.history_embedding.target(inputs.target_features)
        history = self.history_embedding.history(inputs.history_features)
        mask = _sequence_mask(inputs.history_lengths, history.size(1))
        states = self._interest_states(history, inputs.history_lengths)
        attention = self.attention(target, states, mask)
        evolved = states.new_zeros(states.size(0), states.size(-1))
        for step in range(states.size(1)):
            proposed = self.interest_evolution(
                states[:, step], evolved, attention[:, step]
            )
            evolved = torch.where(mask[:, step].unsqueeze(-1), proposed, evolved)
        return target, history, states, evolved

    def _forward_components(
        self, inputs: DIENInput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        context = self.context_embedding(inputs.context_features).flatten(1)
        target, history, states, evolved = self._representations(inputs)
        mask = _sequence_mask(inputs.history_lengths, history.size(1)).unsqueeze(-1)
        history_sum = (history * mask).sum(dim=1)
        prediction_input = torch.cat(
            [context, target, history_sum, target * history_sum, evolved], dim=-1
        )
        logits = self.prediction(prediction_input).squeeze(-1)
        return logits, history, states

    def forward(self, inputs: DIENInput) -> torch.Tensor:
        logits, _, _ = self._forward_components(inputs)
        return logits

    def _auxiliary_loss(
        self,
        inputs: DIENInput,
        history: torch.Tensor,
        states: torch.Tensor,
    ) -> torch.Tensor:
        if inputs.negative_history_features is None:
            raise ValueError("DIEN auxiliary loss requires negative_history_features")
        if history.size(1) < 2:
            return history.sum() * 0.0
        negative = self.history_embedding.history(inputs.negative_history_features)
        valid = _sequence_mask(inputs.history_lengths, history.size(1))[:, 1:]
        previous_states = states[:, :-1]
        positive_logits = self.auxiliary_network(
            torch.cat([previous_states, history[:, 1:]], dim=-1).flatten(0, 1)
        ).view(*valid.shape, 2)
        negative_logits = self.auxiliary_network(
            torch.cat([previous_states, negative[:, 1:]], dim=-1).flatten(0, 1)
        ).view(*valid.shape, 2)
        positive_labels = torch.zeros(valid.numel(), dtype=torch.long, device=valid.device)
        negative_labels = torch.ones(valid.numel(), dtype=torch.long, device=valid.device)
        losses = F.cross_entropy(
            positive_logits.flatten(0, 1), positive_labels, reduction="none"
        ).view_as(valid) + F.cross_entropy(
            negative_logits.flatten(0, 1), negative_labels, reduction="none"
        ).view_as(valid)
        return (losses * valid).sum() / valid.sum().clamp(min=1)

    def auxiliary_loss(self, inputs: DIENInput) -> torch.Tensor:
        _, history, states, _ = self._representations(inputs)
        return self._auxiliary_loss(inputs, history, states)

    def compute_loss(self, inputs: DIENInput, labels: torch.Tensor) -> torch.Tensor:
        logits, history, states = self._forward_components(inputs)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        if self.auxiliary_loss_weight and inputs.negative_history_features is not None:
            loss = loss + self.auxiliary_loss_weight * self._auxiliary_loss(
                inputs, history, states
            )
        return loss


__all__ = ["AUGRUCell", "DIEN", "DIENInput"]
