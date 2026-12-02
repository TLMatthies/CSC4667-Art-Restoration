"""Figures and tables for the slides, generated from comparison_runs/results.csv.

Run from the repository root after comparison.ipynb has finished:
    python make_figures.py

Writes to figures/:
- full_comparison_table.csv / .png   classical vs U-Net on the full training pool
- full_comparison_paired.png          one dot per run, lines join runs with the same seed and fold
- training_size_table.csv / .png      U-Net at 25/50/75/100% of the training pool, plus classical
- training_size_sweep.png             metric vs training-set %, classical mean as a dashed line
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_CSV = Path("comparison_runs") / "results.csv"
FIGURES_DIR = Path("figures")
METRICS = ["IoU", "Precision", "Recall"]
COLORS = {"Classical": "tab:blue", "U-Net": "tab:orange"}
DPI = 300


def mean_std_table(results, by):
    """One row per group: 'mean ± std' for every metric and the number of runs."""
    rows = {}
    for key, runs in results.groupby(by):
        rows[key] = {metric: f"{runs[metric].mean():.4f} ± {runs[metric].std():.4f}" for metric in METRICS}
        rows[key]["Runs"] = len(runs)
    return pd.DataFrame(rows).T


def save_table(table, name, title):
    """Save a table as CSV and as a PNG image."""
    table.to_csv(FIGURES_DIR / f"{name}.csv", index_label="", encoding="utf-8-sig")  # BOM so Excel shows ±

    fig, ax = plt.subplots(figsize=(1.8 * (len(table.columns) + 1), 0.45 * (len(table) + 1) + 0.6))
    ax.axis("off")
    drawn = ax.table(cellText=table.values, rowLabels=table.index, colLabels=table.columns,
                     cellLoc="center", loc="center")
    drawn.auto_set_font_size(False)
    drawn.set_fontsize(11)
    drawn.scale(1, 1.6)
    ax.set_title(title, fontsize=12)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def paired_plot(full, path):
    """Classical vs U-Net per metric; grey lines join the two methods' runs on the same seed and fold."""
    methods = ["Classical", "U-Net"]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 4.5))

    for ax, metric in zip(axes, METRICS):
        paired = full.pivot_table(index=["seed", "fold"], columns="method", values=metric)
        for _, run in paired.iterrows():
            ax.plot([0, 1], [run["Classical"], run["U-Net"]], color="0.75", linewidth=1, zorder=1)
        for x, method in enumerate(methods):
            ax.scatter(np.full(len(paired), x), paired[method], s=25, color=COLORS[method], zorder=2)
            ax.errorbar(x + 0.15, paired[method].mean(), yerr=paired[method].std(),
                        fmt="o", color="black", capsize=5, zorder=3)
        ax.set_xticks([0, 1], methods)
        ax.set_xlim(-0.4, 1.4)
        ax.set_title(metric)

    axes[0].set_ylabel("Test-fold score")
    fig.suptitle("Classical vs. U-Net: 5 folds × 3 seeds (black: mean ± std)")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def sweep_plot(unet, classical, path):
    """U-Net mean ± std per training-set size, with the classical mean as a horizontal dashed line."""
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4.5 * len(METRICS), 4))

    for ax, metric in zip(axes, METRICS):
        by_size = unet.groupby("train_fraction")[metric]
        percentages = [fraction * 100 for fraction in by_size.mean().index]
        ax.errorbar(percentages, by_size.mean(), yerr=by_size.std(), fmt="o-", capsize=5,
                    color=COLORS["U-Net"], label="U-Net")
        ax.axhline(classical[metric].mean(), linestyle="--", color=COLORS["Classical"], label="Classical (mean)")
        ax.set_xticks(percentages)
        ax.set_xlabel("Training set (% of training pool)")
        ax.set_title(metric)

    axes[0].set_ylabel("Test-fold score")
    axes[0].legend()
    fig.suptitle("U-Net training-set size: mean ± std over 5 folds × 3 seeds")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES_DIR.mkdir(exist_ok=True)
    results = pd.read_csv(RESULTS_CSV)
    full = results[results["train_fraction"] == 1.0]
    unet = results[results["method"] == "U-Net"]
    classical = results[results["method"] == "Classical"]

    # Analysis 1: full training pool
    save_table(mean_std_table(full, "method"), "full_comparison_table",
               "Test-fold scores, mean ± std over 5 folds × 3 seeds")
    paired_plot(full, FIGURES_DIR / "full_comparison_paired.png")

    # Analysis 2: U-Net training-set size, classical as the reference row
    sweep_table = mean_std_table(unet, "train_fraction")
    sweep_table.index = [f"U-Net {fraction:.0%}" for fraction in sweep_table.index]
    sweep_table.loc["Classical"] = mean_std_table(classical, "method").loc["Classical"]
    save_table(sweep_table, "training_size_table",
               "Test-fold scores by U-Net training-set size, mean ± std over 5 folds × 3 seeds")
    sweep_plot(unet, classical, FIGURES_DIR / "training_size_sweep.png")

    for path in sorted(FIGURES_DIR.iterdir()):
        print(path.as_posix())
