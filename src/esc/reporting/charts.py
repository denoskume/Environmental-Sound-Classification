"""Scientific figures from evaluated audio predictions.

Problem
-------
Show prompt gains, class performance, ranking accuracy and uncertainty with
readable plots.

Approach
--------
Use Matplotlib and a consistent color convention; keep numerical calculations
in evaluation modules.

Workflow
--------
Render prompt accuracy, cumulative Top-k, class recall, confusion matrix,
similarity margins and AudioSet scatter plots. Save each figure independently.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from esc.classification.prompts import STRATEGY_DISPLAY_NAMES

BLUE = "#2563eb"
TEAL = "#0f766e"
NAVY = "#15293b"
GRAY = "#64748b"
RED = "#b45309"


def setup(ax: Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    """Apply common title, axis and grid styling to a Matplotlib plot.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes modified in place.
    title : str
        Heading for the evaluation figure.
    xlabel : str, optional
        Horizontal axis label with units where applicable.
    ylabel : str, optional
        Vertical axis label with units where applicable.
    """
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.title.set_fontweight("bold")
    ax.title.set_color(NAVY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)


def save(fig: Figure, path: Path) -> None:
    """Save a static figure at the configured resolution and release its resources.

    Parameters
    ----------
    fig : Figure
        Completed evaluation figure.
    path : Path
        Target image filename.
    """
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def export_charts(results: pd.DataFrame, predictions: pd.DataFrame,
                  cls: pd.DataFrame, topk: pd.DataFrame, merged: pd.DataFrame,
                  corr: pd.DataFrame, directory: Path) -> None:
    """Render the six scientific evaluation plots.

    Parameters
    ----------
    results : DataFrame
        Prompt benchmark and accuracy values.
    predictions : DataFrame
        Ranked clip-level predictions.
    cls : DataFrame
        Per-class accuracy.
    topk : DataFrame
        Cumulative recognition metrics.
    merged : DataFrame
        Class metrics joined with AudioSet metadata.
    corr : DataFrame
        Correlation coefficients and p-values.
    directory : Path
        Output folder for the rendered PNG files.
    """
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 10, "axes.labelcolor": NAVY,
                         "xtick.color": NAVY, "ytick.color": NAVY}):
        order = results.sort_values("top1_accuracy")
        labels = order.strategy.map(STRATEGY_DISPLAY_NAMES)
        values = order.top1_accuracy * 100
        colors = [TEAL if s == results.iloc[0].strategy else
                  GRAY if s == "class_only" else BLUE for s in order.strategy]
        fig, ax = plt.subplots(figsize=(9, 5))
        setup(ax, "Prompt strategy performance", "Top-1 accuracy")
        bars = ax.barh(labels, values, color=colors)
        ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9)
        ax.set_xlim(0, 110)
        ax.set_xticks(range(0, 101, 20))
        ax.xaxis.set_major_formatter(PercentFormatter())
        save(fig, directory / "prompt_performance.png")

        fig, ax = plt.subplots(figsize=(9, 5))
        setup(ax, "Top-k accuracy", "k", "Accuracy")
        k = np.arange(1, len(topk) + 1)
        ax.plot(k, topk["Accuracy (%)"], marker="o", color=TEAL, lw=2)
        ax.set_xticks(k)
        ax.set_ylim(89, 101)
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.grid(axis="y", alpha=.18)
        for i in [0, 1, 4, 9]:
            ax.annotate(f"{topk.iloc[i]['Accuracy (%)']:.2f}%",
                        (k[i], topk.iloc[i]["Accuracy (%)"]),
                        xytext=(0, 8), textcoords="offset points", ha="center")
        save(fig, directory / "topk_performance.png")

        ordered = cls.sort_values(["accuracy_percent", "true_class"])
        fig, ax = plt.subplots(figsize=(9, 12))
        setup(ax, "Accuracy by sound class", "Accuracy")
        ax.barh(ordered.true_class.str.replace("_", " "),
                ordered.accuracy_percent,
                color=[RED if x < 80 else TEAL if x == 100 else BLUE
                       for x in ordered.accuracy_percent])
        ax.set_xlim(0, 105)
        ax.xaxis.set_major_formatter(PercentFormatter())
        ax.axvline(predictions.correct.mean() * 100, color=GRAY, ls="--",
                   label="Overall accuracy")
        ax.legend(loc="lower right", frameon=False)
        save(fig, directory / "classwise_performance.png")

        labels = sorted(predictions.true_class.unique())
        matrix = pd.crosstab(predictions.true_class, predictions.predicted_class).reindex(
            index=labels, columns=labels, fill_value=0)
        fig, ax = plt.subplots(figsize=(13, 12))
        im = ax.imshow(matrix.to_numpy(), cmap="Blues", vmin=0)
        ax.set(title="Confusion matrix — best prompt", xlabel="Predicted class", ylabel="True class")
        ax.set_xticks(range(len(labels)), [s.replace("_", " ") for s in labels],
                      rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), [s.replace("_", " ") for s in labels], fontsize=7)
        fig.colorbar(im, ax=ax, label="Audio clips", shrink=.8)
        save(fig, directory / "confusion_matrix.png")

        fig, ax = plt.subplots(figsize=(9, 5))
        setup(ax, "Similarity margin by prediction outcome", "Top-1 − Top-2 cosine similarity", "Audio clips")
        bins = np.linspace(0, max(float(predictions.margin.max()), .001), 31)
        for correct, color, label in [(True, BLUE, "Correct"), (False, RED, "Incorrect")]:
            ax.hist(predictions.loc[predictions.correct.eq(correct), "margin"],
                    bins=bins, color=color, alpha=.65, label=label)
        ax.legend(frameon=False)
        save(fig, directory / "similarity_margin.png")

        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, constrained_layout=True)
        for i, (ax, x, label, title) in enumerate(zip(
            axes, ["AudioSet Quality (%)", "log10_AudioSet_Videos"],
            ["AudioSet quality (%)", "log10(AudioSet videos)"],
            ["Quality", "Coverage"]
        )):
            setup(ax, f"{title} — r = {corr.iloc[i]['Pearson r']:.3f}", label,
                  "ESC-50 accuracy" if i == 0 else "")
            ax.scatter(merged[x], merged["accuracy_percent"], color=BLUE, alpha=.72, s=35)
            ax.set_ylim(0, 105)
            ax.yaxis.set_major_formatter(PercentFormatter())
        save(fig, directory / "audioset_correlations.png")
