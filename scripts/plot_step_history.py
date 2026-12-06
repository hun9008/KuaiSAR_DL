#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_LABELS = {
    "wide_deep": "Wide & Deep",
    "deepfm": "DeepFM",
    "dcnv2": "DCNv2",
    "din": "DIN",
    "dien": "DIEN",
    "hyformer": "HyFormer",
}
TASK_LABELS = {"forward": "Share", "end_30m": "END30"}


def _mean_std(histories: list[dict[int, dict]], steps: list[int], key: str):
    values = [[history[step][key] for history in histories] for step in steps]
    means = [statistics.fmean(items) for items in values]
    stds = [statistics.pstdev(items) if len(items) > 1 else 0.0 for items in values]
    return means, stds


def plot_histories(
    history_paths: list[Path], metrics_paths: list[Path], output: Path
) -> None:
    raw_histories = [
        json.loads(path.read_text(encoding="utf-8")) for path in history_paths
    ]
    if any(not history for history in raw_histories):
        raise ValueError("history is empty")
    metrics_list = [
        json.loads(path.read_text(encoding="utf-8")) for path in metrics_paths
    ]
    histories = [
        {row["global_step"]: row for row in history} for history in raw_histories
    ]
    common_steps = set(histories[0])
    for history in histories[1:]:
        common_steps &= set(history)
    steps = sorted(common_steps)
    if not steps:
        raise ValueError("histories have no common global steps")

    train_loss, train_loss_std = _mean_std(histories, steps, "train_loss")
    valid_auc, valid_auc_std = _mean_std(histories, steps, "valid_auc")
    valid_logloss, valid_logloss_std = _mean_std(
        histories, steps, "valid_logloss"
    )
    common_epochs = set(row["epoch"] for row in raw_histories[0])
    for history in raw_histories[1:]:
        common_epochs &= set(row["epoch"] for row in history)
    epoch_ends = {
        epoch: statistics.fmean(
            max(row["global_step"] for row in history if row["epoch"] == epoch)
            for history in raw_histories
        )
        for epoch in sorted(common_epochs)
    }
    best_index = max(range(len(steps)), key=lambda index: valid_auc[index])
    best_step = steps[best_index]

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    colors = ("#2f7ed8", "#00a087", "#e76f51")
    series = (
        (train_loss, train_loss_std, "Train loss", "Epoch-cumulative BCE loss"),
        (valid_auc, valid_auc_std, "Validation AUC", "AUC"),
        (valid_logloss, valid_logloss_std, "Validation logloss", "Logloss"),
    )

    previous_end = 0
    for epoch, epoch_end in epoch_ends.items():
        if epoch % 2 == 0:
            for axis in axes:
                axis.axvspan(previous_end, epoch_end, color="#f2f2f2", zorder=0)
        for axis in axes:
            axis.axvline(epoch_end, color="#888888", linestyle=":", linewidth=1)
        previous_end = epoch_end

    for axis, (values, stds, label, ylabel), color in zip(axes, series, colors):
        axis.plot(steps, values, marker="o", markersize=4, linewidth=2, color=color)
        if len(histories) > 1:
            axis.fill_between(
                steps,
                [value - std for value, std in zip(values, stds)],
                [value + std for value, std in zip(values, stds)],
                color=color,
                alpha=0.16,
                linewidth=0,
            )
        axis.axvline(best_step, color="#c62828", linestyle="--", linewidth=1.5)
        axis.set_ylabel(ylabel)
        axis.set_title(label, loc="left", fontsize=12, fontweight="bold")
        axis.grid(axis="y", alpha=0.3)

    axes[1].scatter(
        [best_step], [valid_auc[best_index]], marker="*", s=180,
        color="#c62828", edgecolor="white", linewidth=0.8, zorder=5,
        label=f"Best AUC {valid_auc[best_index]:.6f} @ step {best_step}",
    )
    axes[1].legend(loc="best", frameon=True)
    axes[2].set_xlabel("Global optimizer step")

    metrics = metrics_list[0]
    model = metrics.get("model", "model")
    task = metrics.get("task", "task")
    seeds = sorted(item.get("seed") for item in metrics_list)
    seed_label = (
        f"seed {seeds[0]}" if len(seeds) == 1
        else f"mean ± std over seeds {','.join(map(str, seeds))}"
    )
    title = (
        f"{MODEL_LABELS.get(model, model)} · {TASK_LABELS.get(task, task.title())} · "
        f"{seed_label}"
    )
    fig.suptitle(title, fontsize=16, fontweight="bold")
    if metrics_list:
        best_valid_auc = max(valid_auc)
        test_auc = statistics.fmean(item["test_auc"] for item in metrics_list)
        test_logloss = statistics.fmean(
            item["test_logloss"] for item in metrics_list
        )
        fig.text(
            0.5,
            0.015,
            f"Best mean valid AUC: {best_valid_auc:.6f}  |  "
            f"Mean test AUC: {test_auc:.6f}  |  "
            f"Mean test logloss: {test_logloss:.6f}",
            ha="center",
            fontsize=10,
        )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot step-level training history")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--history", nargs="+", type=Path)
    mode.add_argument("--run-root", type=Path)
    parser.add_argument("--metrics", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()

    if args.history:
        if not args.output:
            parser.error("--output is required with --history")
        metrics_paths = args.metrics or [
            path.with_name("metrics.json") for path in args.history
        ]
        if len(metrics_paths) != len(args.history):
            parser.error("--history and --metrics counts must match")
        plot_histories(args.history, metrics_paths, args.output)
        return

    if not args.output_dir:
        parser.error("--output-dir is required with --run-root")
    groups: dict[tuple[str, str], list[tuple[int, Path]]] = defaultdict(list)
    for metrics_path in args.run_root.glob("*/metrics.json"):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics.get("seed") in args.seeds:
            groups[(metrics["model"], metrics["task"])].append(
                (metrics["seed"], metrics_path)
            )
    expected_seeds = sorted(args.seeds)
    for (model, task), seed_paths in sorted(groups.items()):
        seed_paths.sort()
        found_seeds = [seed for seed, _ in seed_paths]
        if found_seeds != expected_seeds:
            raise ValueError(
                f"{model}/{task}: expected seeds {expected_seeds}, found {found_seeds}"
            )
        metrics_paths = [path for _, path in seed_paths]
        history_paths = [path.with_name("history.json") for path in metrics_paths]
        output = args.output_dir / f"{model}__{task}__seed_mean.png"
        plot_histories(history_paths, metrics_paths, output)
    print(f"Generated {len(groups)} plots in {args.output_dir}")


if __name__ == "__main__":
    main()
