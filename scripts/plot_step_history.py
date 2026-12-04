#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot step-level training history")
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    history = json.loads(args.history.read_text(encoding="utf-8"))
    if not history:
        parser.error("history is empty")
    metrics_path = args.metrics or args.history.with_name("metrics.json")
    metrics = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else {}
    )

    steps = [row["global_step"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    valid_auc = [row["valid_auc"] for row in history]
    valid_logloss = [row["valid_logloss"] for row in history]
    epochs = [row["epoch"] for row in history]

    epoch_ends = {
        epoch: max(row["global_step"] for row in history if row["epoch"] == epoch)
        for epoch in sorted(set(epochs))
    }
    best_index = max(range(len(history)), key=lambda index: valid_auc[index])
    best_step = steps[best_index]

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    colors = ("#2f7ed8", "#00a087", "#e76f51")
    series = (
        (train_loss, "Train loss", "Epoch-cumulative BCE loss"),
        (valid_auc, "Validation AUC", "AUC"),
        (valid_logloss, "Validation logloss", "Logloss"),
    )

    previous_end = 0
    for epoch, epoch_end in epoch_ends.items():
        if epoch % 2 == 0:
            for axis in axes:
                axis.axvspan(previous_end, epoch_end, color="#f2f2f2", zorder=0)
        for axis in axes:
            axis.axvline(epoch_end, color="#888888", linestyle=":", linewidth=1)
        previous_end = epoch_end

    for axis, (values, label, ylabel), color in zip(axes, series, colors):
        axis.plot(steps, values, marker="o", markersize=4, linewidth=2, color=color)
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

    title = (
        f"{metrics.get('model', 'Model').upper()} · {metrics.get('task', 'task')} · "
        f"seed {metrics.get('seed', '?')} · step-level evaluation"
    )
    fig.suptitle(title, fontsize=16, fontweight="bold")
    if metrics:
        fig.text(
            0.5,
            0.015,
            f"Best valid AUC: {metrics.get('best_valid_auc', float('nan')):.6f}  |  "
            f"Test AUC: {metrics.get('test_auc', float('nan')):.6f}  |  "
            f"Test logloss: {metrics.get('test_logloss', float('nan')):.6f}",
            ha="center",
            fontsize=10,
        )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
