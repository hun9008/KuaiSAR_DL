import pytest
import torch

from kuaisar_xtr.model import (
    DIEN,
    DIENInput,
    DIN,
    DINInput,
    MODEL_REGISTRY,
    ModelInput,
    build_model,
)
from kuaisar_xtr.model.dcnv2 import CrossLayer
from kuaisar_xtr.model.dien import AUGRUCell
from kuaisar_xtr.constants import CATEGORICAL_FEATURES


STATIC_MODELS = sorted(set(MODEL_REGISTRY) - {"hyformer", "din", "dien"})


@pytest.mark.parametrize("name", STATIC_MODELS)
def test_static_model_forward_and_backward(name: str) -> None:
    vocab = [31, 41, 7, 7, 7, 7, 11, 13, 5, 5, 25, 8]
    model = build_model(
        name,
        vocab,
        dim=8,
        hidden_dims=(16, 8),
        feature_names=CATEGORICAL_FEATURES,
        wide_cross_bucket_size=101,
    )
    x = torch.stack([torch.randint(1, size, (6,)) for size in vocab], dim=1)
    output = model(x)
    assert output.shape == (6,)
    torch.nn.functional.binary_cross_entropy_with_logits(
        output, torch.randint(0, 2, (6,)).float()
    ).backward()


def _hyformer_kwargs() -> dict:
    # One sequence domain, one query and two NS tokens gives T=3; d_model=12
    # satisfies the original full RankMixer constraint d_model % T == 0.
    return {
        "user_int_feature_specs": [(10, 0, 1)],
        "item_int_feature_specs": [(20, 0, 1)],
        "user_dense_dim": 0,
        "item_dense_dim": 0,
        "seq_vocab_sizes": {"interaction": [30, 8]},
        "user_ns_groups": [[0]],
        "item_ns_groups": [[0]],
        "d_model": 12,
        "emb_dim": 4,
        "num_queries": 1,
        "num_hyformer_blocks": 2,
        "num_heads": 3,
        "seq_encoder_type": "transformer",
        "hidden_mult": 2,
        "dropout_rate": 0.0,
        "seq_top_k": 3,
        "seq_causal": False,
        "action_num": 1,
        "num_time_buckets": 6,
        "rank_mixer_mode": "full",
        "use_rope": True,
        "ns_tokenizer_type": "group",
    }


def _hyformer_input() -> ModelInput:
    batch_size, seq_len = 3, 4
    return ModelInput(
        user_int_feats=torch.tensor([[1], [2], [3]]),
        item_int_feats=torch.tensor([[4], [5], [6]]),
        user_dense_feats=torch.empty(batch_size, 0),
        item_dense_feats=torch.empty(batch_size, 0),
        seq_data={
            "interaction": torch.tensor(
                [
                    [[1, 2, 3, 0], [1, 2, 3, 0]],
                    [[4, 5, 0, 0], [2, 3, 0, 0]],
                    [[6, 7, 8, 9], [3, 4, 5, 6]],
                ]
            )
        },
        seq_lens={"interaction": torch.tensor([3, 2, 4])},
        seq_time_buckets={
            "interaction": torch.tensor([[1, 2, 3, 0], [1, 2, 0, 0], [1, 2, 3, 4]])
        },
    )


def test_hyformer_single_domain_forward_and_backward() -> None:
    model = build_model(
        "hyformer", [], dim=0, hidden_dims=(), hyformer_kwargs=_hyformer_kwargs()
    )
    logits = model(_hyformer_input())
    assert logits.shape == (3, 1)
    torch.nn.functional.binary_cross_entropy_with_logits(
        logits.squeeze(-1), torch.tensor([0.0, 1.0, 0.0])
    ).backward()


def test_hyformer_requires_sequence_schema() -> None:
    with pytest.raises(ValueError, match="sequence schema"):
        build_model("hyformer", [], dim=0, hidden_dims=())


def test_hyformer_accepts_empty_sequence_domain() -> None:
    model = build_model(
        "hyformer", [], dim=0, hidden_dims=(), hyformer_kwargs=_hyformer_kwargs()
    ).eval()
    inputs = _hyformer_input()
    inputs = inputs._replace(
        seq_data={key: torch.zeros_like(value) for key, value in inputs.seq_data.items()},
        seq_lens={key: torch.zeros_like(value) for key, value in inputs.seq_lens.items()},
        seq_time_buckets={
            key: torch.zeros_like(value)
            for key, value in inputs.seq_time_buckets.items()
        },
    )
    with torch.no_grad():
        assert torch.isfinite(model(inputs)).all()


def test_wide_deep_builds_all_declared_crosses() -> None:
    vocab = [31, 41, 7, 7, 7, 7, 11, 13, 5, 5, 25, 8]
    model = build_model(
        "wide_deep",
        vocab,
        dim=4,
        hidden_dims=(8,),
        feature_names=CATEGORICAL_FEATURES,
        wide_cross_bucket_size=101,
    )
    assert len(model.cross_embeddings) == 6
    assert model.cross_bucket_size == 101


def test_wide_deep_cross_hash_uses_both_fields() -> None:
    vocab = [31, 41, 7, 7, 7, 7, 11, 13, 5, 5, 25, 8]
    model = build_model(
        "wide_deep",
        vocab,
        dim=4,
        hidden_dims=(8,),
        feature_names=CATEGORICAL_FEATURES,
        wide_cross_bucket_size=101,
    )
    user_index = CATEGORICAL_FEATURES.index("user_id")
    item_index = CATEGORICAL_FEATURES.index("item_id")
    values = torch.ones(3, len(CATEGORICAL_FEATURES), dtype=torch.long)
    values[1, user_index] = 2
    values[2, item_index] = 2

    left, right = model.cross_indices[0]
    cross_ids = torch.remainder(
        torch.bitwise_xor(
            values[:, left] * 1_000_003,
            values[:, right] * 97,
        ),
        model.cross_bucket_size,
    )
    assert cross_ids[0] != cross_ids[1]
    assert cross_ids[0] != cross_ids[2]


def _history_kwargs(model: str) -> dict:
    kwargs = {
        "context_vocab_sizes": [11, 7, 5],
        "target_vocab_sizes": [31, 13],
        "dim": 4,
        "hidden_dims": (16, 8),
        "dropout": 0.0,
    }
    if model == "dien":
        kwargs["auxiliary_loss_weight"] = 0.5
    return kwargs


def _history_tensors() -> dict[str, torch.Tensor]:
    return {
        "context_features": torch.tensor(
            [[1, 2, 3], [2, 3, 4], [3, 4, 1], [4, 5, 2]]
        ),
        "target_features": torch.tensor([[5, 2], [6, 3], [7, 4], [8, 5]]),
        "history_features": torch.tensor(
            [
                [[1, 1], [2, 2], [3, 3], [0, 0]],
                [[4, 2], [5, 3], [0, 0], [0, 0]],
                [[6, 4], [7, 5], [8, 6], [9, 7]],
                [[0, 0], [0, 0], [0, 0], [0, 0]],
            ]
        ),
        "history_lengths": torch.tensor([3, 2, 4, 0]),
        "negative_history_features": torch.tensor(
            [
                [[10, 4], [11, 5], [12, 6], [0, 0]],
                [[13, 6], [14, 7], [0, 0], [0, 0]],
                [[15, 8], [16, 9], [17, 10], [18, 11]],
                [[0, 0], [0, 0], [0, 0], [0, 0]],
            ]
        ),
    }


def _din_input() -> DINInput:
    tensors = _history_tensors()
    return DINInput(
        tensors["context_features"],
        tensors["target_features"],
        tensors["history_features"],
        tensors["history_lengths"],
    )


def _dien_input() -> DIENInput:
    return DIENInput(**_history_tensors())


@pytest.mark.parametrize("name,model_type", [("din", DIN), ("dien", DIEN)])
def test_history_model_forward_and_backward(name: str, model_type: type) -> None:
    model = build_model(
        name, [], dim=0, hidden_dims=(), history_kwargs=_history_kwargs(name)
    )
    assert isinstance(model, model_type)
    inputs = _dien_input() if name == "dien" else _din_input()
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
    logits = model(inputs)
    assert logits.shape == (4,)
    if isinstance(model, DIEN):
        loss = model.compute_loss(inputs, labels)
        assert model.auxiliary_loss(inputs).item() > 0
    else:
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()


def test_history_models_require_schema() -> None:
    for name in ("din", "dien"):
        with pytest.raises(ValueError, match="history schema"):
            build_model(name, [], dim=0, hidden_dims=())


def test_din_is_invariant_to_valid_history_order_in_eval() -> None:
    model = DIN(**_history_kwargs("din")).eval()
    inputs = _din_input()
    permuted = inputs._replace(history_features=inputs.history_features.clone())
    permuted.history_features[0, :3] = permuted.history_features[0, [2, 0, 1]]
    with torch.no_grad():
        original_logit = model(inputs)[0]
        permuted_logit = model(permuted)[0]
    assert torch.allclose(original_logit, permuted_logit, atol=1e-6)


def test_dcnv2_parallel_branch_keeps_last_hidden_vector() -> None:
    model = build_model("dcnv2", [9, 11, 5], dim=4, hidden_dims=(16, 8))
    assert model.output.in_features == 3 * 4 + 8


def test_dcnv2_bias_is_inside_cross_product() -> None:
    layer = CrossLayer(2)
    with torch.no_grad():
        layer.projection.weight.zero_()
        layer.projection.bias.copy_(torch.tensor([2.0, 3.0]))
    x0 = torch.tensor([[5.0, 7.0]])
    current = torch.tensor([[11.0, 13.0]])
    assert torch.equal(layer(x0, current), torch.tensor([[21.0, 34.0]]))


def test_augru_matches_reference_gate_equation() -> None:
    torch.manual_seed(7)
    cell = AUGRUCell(3, 3)
    x = torch.randn(2, 3)
    hidden = torch.randn(2, 3)
    reset, retention = torch.sigmoid(
        cell.gates(torch.cat([x, hidden], dim=-1))
    ).chunk(2, dim=-1)
    candidate = torch.tanh(
        cell.candidate(torch.cat([x, reset * hidden], dim=-1))
    )

    # Reference VecAttGRU: attention=1 forces the candidate; attention=0
    # reduces to its ordinary GRU retention update.
    assert torch.allclose(cell(x, hidden, torch.ones(2)), candidate)
    expected_zero_attention = retention * hidden + (1.0 - retention) * candidate
    assert torch.allclose(
        cell(x, hidden, torch.zeros(2)), expected_zero_attention
    )


def test_dien_auxiliary_network_is_two_class_sigmoid_mlp() -> None:
    model = DIEN(**_history_kwargs("dien"))
    assert model.auxiliary_network.network[-1].out_features == 2
    assert (
        sum(
            isinstance(layer, torch.nn.Sigmoid)
            for layer in model.auxiliary_network.network
        )
        == 2
    )
