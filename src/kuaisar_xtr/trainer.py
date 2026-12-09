from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .data import (
    ITEM_FEATURES,
    MERGED_FEATURES,
    ParquetBatchDataset,
    SequenceBatch,
    SequenceHistoryStore,
    load_data_spec,
    split_path,
)
from .model import DIEN, DIENInput, DINInput, ModelInput, build_model
from .utils import atomic_json_dump, resolve_device, set_seed


SEQUENCE_MODELS = {"din", "dien", "hyformer"}
CONTEXT_FEATURES = (
    "user_id",
    "onehot_feat1",
    "onehot_feat2",
    "search_active_level",
    "rec_active_level",
    "event_hour",
    "event_dow",
)
TARGET_FEATURES = ITEM_FEATURES


def _to_device(batch: SequenceBatch, device: torch.device) -> SequenceBatch:
    return SequenceBatch(
        *(value.to(device, non_blocking=True) if value is not None else None for value in batch)
    )


def _adapt_sequence_input(
    model_name: str,
    batch: SequenceBatch,
    feature_index: dict[str, int],
) -> DINInput | DIENInput | ModelInput:
    static = batch.static_features
    context = static[:, [feature_index[name] for name in CONTEXT_FEATURES]]
    target_items = static[:, [feature_index[name] for name in TARGET_FEATURES]]
    target = static.new_zeros((static.size(0), len(MERGED_FEATURES)))
    target[:, 0] = 1
    target[:, 1 : 1 + len(TARGET_FEATURES)] = target_items
    if model_name == "din":
        return DINInput(
            context, target, batch.merged_history, batch.merged_lengths
        )
    if model_name == "dien":
        return DIENInput(
            context,
            target,
            batch.merged_history,
            batch.merged_lengths,
            batch.negative_history,
        )
    batch_size = static.size(0)
    return ModelInput(
        user_int_feats=context,
        item_int_feats=target_items,
        user_dense_feats=static.new_empty((batch_size, 0), dtype=torch.float32),
        item_dense_feats=static.new_empty((batch_size, 0), dtype=torch.float32),
        seq_data={
            "rec": batch.rec_history.transpose(1, 2),
            "search": batch.search_history.transpose(1, 2),
        },
        seq_lens={"rec": batch.rec_lengths, "search": batch.search_lengths},
        seq_time_buckets={
            "rec": batch.rec_time_buckets,
            "search": batch.search_time_buckets,
        },
    )


def _forward_logits(model: nn.Module, inputs) -> torch.Tensor:
    logits = model(inputs)
    return logits.squeeze(-1) if logits.ndim == 2 and logits.size(-1) == 1 else logits


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    model_name: str,
    feature_index: dict[str, int],
) -> dict[str, float | int | None]:
    model.eval()
    labels, scores = [], []
    for batch, y in loader:
        y = y.to(device, non_blocking=True)
        if isinstance(batch, SequenceBatch):
            batch = _to_device(batch, device)
            inputs = _adapt_sequence_input(model_name, batch, feature_index)
        else:
            inputs = batch.to(device, non_blocking=True)
        logits = _forward_logits(model, inputs)
        labels.append(y.cpu().numpy())
        scores.append(torch.sigmoid(logits).cpu().numpy())
    if not labels:
        return {"rows": 0, "auc": None, "logloss": None}
    y_true, y_score = np.concatenate(labels), np.concatenate(scores)
    auc = float(roc_auc_score(y_true, y_score)) if np.unique(y_true).size == 2 else None
    return {"rows": int(y_true.size), "auc": auc, "logloss": float(log_loss(y_true, y_score, labels=[0, 1]))}


def _reset_embeddings(model: nn.Module, optimizer: torch.optim.Optimizer) -> int:
    """MEDA: fresh embedding tables (padding row kept at zero) and fresh Adam moments."""
    count = 0
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Embedding):
                weight = module.weight
                if module.padding_idx is not None:
                    nn.init.xavier_uniform_(weight[1:])
                    weight[module.padding_idx].zero_()
                else:
                    nn.init.xavier_uniform_(weight)
                optimizer.state.pop(weight, None)
                count += 1
    return count


def run_experiment(config: ExperimentConfig) -> dict:
    if config.eval_steps is not None and config.eval_steps <= 0:
        raise ValueError("eval_steps must be positive")
    set_seed(config.seed)
    features, vocab_sizes = load_data_spec(config.data_dir)
    feature_index = {name: index for index, name in enumerate(features)}
    model_name = config.model.lower()
    device = resolve_device(config.device)
    run_name = f"{config.model}__{config.task}__{config.regime}__seed{config.seed}"
    run_dir = Path(config.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_dump(config.to_dict(), run_dir / "config.json")

    effective_batch_size = config.batch_size
    sequence_store = None
    if model_name in SEQUENCE_MODELS:
        sequence_store = SequenceHistoryStore(
            config.data_dir,
            rec_history_length=config.rec_history_length,
            search_history_length=config.search_history_length,
            num_time_buckets=config.num_time_buckets,
            seed=config.seed,
        )
    datasets = {
        split: ParquetBatchDataset(
            split_path(config.data_dir, config.regime, config.task, split), features,
            config.task, effective_batch_size, split == "train", config.seed,
            drop_singleton=split == "train",
            sequence_store=sequence_store,
            include_negative_history=(model_name == "dien" and split == "train"),
        )
        for split in ("train", "valid", "test")
    }
    loaders = {
        split: DataLoader(ds, batch_size=None, num_workers=config.num_workers, pin_memory=device.type == "cuda")
        for split, ds in datasets.items()
    }
    history_kwargs = None
    hyformer_kwargs = None
    if sequence_store is not None:
        context_indices = [feature_index[name] for name in CONTEXT_FEATURES]
        target_indices = [feature_index[name] for name in TARGET_FEATURES]
        context_vocab = [vocab_sizes[index] for index in context_indices]
        target_vocab = sequence_store.merged_vocab_sizes
        history_kwargs = {
            "context_vocab_sizes": context_vocab,
            "target_vocab_sizes": target_vocab,
            "dim": config.embedding_dim,
            "hidden_dims": config.hidden_dims,
        }
        if model_name == "dien":
            history_kwargs["auxiliary_loss_weight"] = (
                config.dien_auxiliary_loss_weight
            )
        # One grouped user token, one grouped item token and two queries give
        # T=4, retaining the original full RankMixer with the usual d_model=32.
        d_model = max(4, ((config.embedding_dim + 3) // 4) * 4)
        num_heads = next(
            heads for heads in (4, 2, 1) if d_model % heads == 0
        )
        hyformer_kwargs = {
            "user_int_feature_specs": [
                (vocab_sizes[index] - 1, offset, 1)
                for offset, index in enumerate(context_indices)
            ],
            "item_int_feature_specs": [
                (vocab_sizes[index] - 1, offset, 1)
                for offset, index in enumerate(target_indices)
            ],
            "user_dense_dim": 0,
            "item_dense_dim": 0,
            "seq_vocab_sizes": {
                "rec": [size - 1 for size in sequence_store.rec_vocab_sizes],
                "search": [size - 1 for size in sequence_store.search_vocab_sizes],
            },
            "user_ns_groups": [list(range(len(context_indices)))],
            "item_ns_groups": [list(range(len(target_indices)))],
            "d_model": d_model,
            "emb_dim": config.embedding_dim,
            "num_queries": 1,
            "num_hyformer_blocks": 2,
            "num_heads": num_heads,
            "seq_encoder_type": "transformer",
            "hidden_mult": 4,
            "dropout_rate": 0.01,
            "seq_top_k": config.rec_history_length,
            "seq_causal": False,
            "action_num": 1,
            "num_time_buckets": config.num_time_buckets,
            "rank_mixer_mode": "full",
            "use_rope": False,
            "ns_tokenizer_type": "group",
        }
    model = build_model(
        config.model,
        vocab_sizes,
        config.embedding_dim,
        config.hidden_dims,
        feature_names=features,
        wide_cross_bucket_size=config.wide_cross_bucket_size,
        history_kwargs=history_kwargs,
        hyformer_kwargs=hyformer_kwargs,
    ).to(device)
    print(
        f"[START] model={config.model} task={config.task} regime={config.regime} "
        f"device={device} train_batch_size={effective_batch_size}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    best_auc, stale, history = -float("inf"), 0, []
    best_epoch, best_epoch_step, best_step, global_step = None, None, None, 0
    started = time.time()
    checkpoint = run_dir / "best.pt"

    def validate(epoch: int, step: int, total_loss: float, total_rows: int) -> None:
        nonlocal best_auc, best_epoch, best_epoch_step, best_step
        valid = evaluate(model, loaders["valid"], device, model_name, feature_index)
        record = {
            "epoch": epoch,
            "step": step,
            "global_step": global_step,
            "train_rows": total_rows,
            "train_loss": total_loss / max(total_rows, 1),
            **{f"valid_{key}": value for key, value in valid.items()},
        }
        history.append(record)
        atomic_json_dump(history, run_dir / "history.json")
        print(
            f"[VALID epoch={epoch}/{config.epochs} step={step} "
            f"global_step={global_step}] model={config.model} task={config.task} "
            f"regime={config.regime} train_loss={record['train_loss']:.6f} "
            f"valid_auc={valid['auc']} valid_logloss={valid['logloss']}",
            flush=True,
        )
        score = valid["auc"] if valid["auc"] is not None else -float("inf")
        if score > best_auc:
            best_auc = score
            best_epoch, best_epoch_step, best_step = epoch, step, global_step
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config.to_dict(),
                    "features": features,
                    "vocab_sizes": vocab_sizes,
                    "epoch": epoch,
                    "step": step,
                    "global_step": global_step,
                },
                checkpoint,
            )
    epochs_ran = 0
    for epoch in range(1, config.epochs + 1):
        epochs_ran = epoch
        best_auc_before_epoch = best_auc
        datasets["train"].set_epoch(epoch)
        model.train()
        if config.reset_embeddings_each_epoch and epoch > 1:
            reset = _reset_embeddings(model, optimizer)
            print(f"[MEDA] epoch {epoch}: re-initialized {reset} embedding tables", flush=True)
        total_loss, total_rows = 0.0, 0
        last_eval_step = 0
        step = 0
        for step, (batch, y) in enumerate(loaders["train"], start=1):
            y = y.to(device, non_blocking=True)
            if isinstance(batch, SequenceBatch):
                batch = _to_device(batch, device)
                inputs = _adapt_sequence_input(model_name, batch, feature_index)
            else:
                inputs = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if isinstance(model, DIEN):
                loss = model.compute_loss(inputs, y)
            else:
                logits = _forward_logits(model, inputs)
                loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            global_step += 1
            total_loss += float(loss.item()) * y.numel()
            total_rows += y.numel()
            if config.eval_steps and global_step % config.eval_steps == 0:
                validate(epoch, step, total_loss, total_rows)
                last_eval_step = step
                model.train()
            if config.max_train_steps and step >= config.max_train_steps:
                break
        if step != last_eval_step:
            validate(epoch, step, total_loss, total_rows)
        if best_auc > best_auc_before_epoch:
            stale = 0
        else:
            stale += 1
        if stale >= config.patience:
            break
    if not checkpoint.exists():
        torch.save({"model": model.state_dict(), "config": config.to_dict(), "features": features, "vocab_sizes": vocab_sizes}, checkpoint)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    test = evaluate(model, loaders["test"], device, model_name, feature_index)
    result = {
        "run_name": run_name, "model": config.model, "task": config.task, "regime": config.regime,
        "seed": config.seed, "best_valid_auc": None if best_auc == -float("inf") else best_auc,
        "best_epoch": best_epoch, "best_epoch_step": best_epoch_step,
        "best_step": best_step,
        **{f"test_{k}": v for k, v in test.items()}, "epochs_ran": epochs_ran,
        "validation_checks": len(history),
        "elapsed_seconds": round(time.time() - started, 3),
    }
    atomic_json_dump(result, run_dir / "metrics.json")
    print(
        f"[DONE] model={config.model} task={config.task} regime={config.regime} "
        f"test_auc={result['test_auc']} test_logloss={result['test_logloss']} "
        f"elapsed_seconds={result['elapsed_seconds']}",
        flush=True,
    )
    return result
