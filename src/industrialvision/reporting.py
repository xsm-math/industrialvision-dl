import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def write_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_history(history: list[dict], path: Path, title: str) -> None:
    plt.style.use("default")
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    for ax, (metric, label) in zip(
        axes,
        (("loss", "Cross-entropy"), ("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")),
        strict=True,
    ):
        for subset, display, color in (
            ("train", "Train", "#51606f"),
            ("val", "Validation", "#0d7377"),
        ):
            ax.plot(
                epochs,
                [row[f"{subset}_{metric}"] for row in history],
                "o-",
                color=color,
                label=display,
            )
        ax.set(xlabel="Epoch", ylabel=label)
        if len(epochs) <= 12:
            ax.set_xticks(epochs)
        if metric != "loss":
            ax.set_ylim(0, 1.04)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle(title)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def plot_confusion(metrics: dict, path: Path, title: str) -> None:
    counts = np.asarray(metrics["confusion_matrix"])
    labels = [name.replace("_", " ") for name in metrics["class_names"]]
    fig, ax = plt.subplots(figsize=(6.5, 5.6), constrained_layout=True)
    heatmap = ax.imshow(counts, cmap="Blues", vmin=0)
    fig.colorbar(heatmap, ax=ax, shrink=0.8, label="Image count")
    ticks = range(len(labels))
    ax.set_xticks(ticks, labels, rotation=30, ha="right")
    ax.set_yticks(ticks, labels)
    ax.set(xlabel="Predicted class", ylabel="True class", title=title)
    for (row, col), n in np.ndenumerate(counts):
        color = "white" if n > counts.max() * 0.55 else "#142632"
        ax.text(col, row, str(n), ha="center", va="center", color=color)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def plot_robustness(rows: list[dict], metric: str, path: Path) -> None:
    variants = list(dict.fromkeys(row["variant"] for row in rows))
    colors = ("#405463", "#a04a31", "#097b75", "#5968ac", "#c58424")
    markers = ("o", "D", "s", "^", "P")
    fig, axes = plt.subplots(
        1, 3, figsize=(13.0, 4.6), sharey=True, layout="constrained"
    )
    for ax, (family, xlabel, clean_x) in zip(
        axes,
        (
            ("noise", "Gaussian noise σ (scaled to [0, 1])", 0.0),
            ("blur", "Gaussian blur σ (pixels)", 0.0),
            ("brightness", "Intensity multiplier", 1.0),
        ),
        strict=True,
    ):
        for i, variant in enumerate(variants):
            points = sorted(
                (
                    clean_x if row["corruption"] == "clean" else row["strength"],
                    row[f"mean_{metric}"],
                    row[f"sd_{metric}"],
                )
                for row in rows
                if row["variant"] == variant and row["corruption"] in (family, "clean")
            )
            x, center, spread = np.asarray(points).T
            color = colors[i % len(colors)]
            ax.plot(
                x, center, marker=markers[i % len(markers)], color=color, label=variant
            )
            ax.fill_between(
                x,
                np.maximum(0, center - spread),
                np.minimum(1, center + spread),
                color=color,
                alpha=0.09,
            )
        ax.set(xlabel=xlabel, title=family.capitalize(), ylim=(0, 1.03))
        ax.grid(alpha=0.2)
        ax.axvline(clean_x, color="#71828b", alpha=0.5, linestyle="--", linewidth=1)
    label = "Accuracy" if metric == "accuracy" else "Macro-F1"
    axes[0].set_ylabel(label)
    axes[1].legend(frameon=False, loc="lower center", fontsize=8)
    fig.suptitle(f"NEU-CLS test | {label}, mean ± sample SD across training seeds")
    fig.savefig(path, dpi=155)
    plt.close(fig)
