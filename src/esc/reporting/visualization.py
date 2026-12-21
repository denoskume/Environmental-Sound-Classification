"""Evaluation tables and static figures.

Problem
-------
Communicate prompt performance, class errors and correlations with
reproducible figures.

Approach
--------
Use Matplotlib with a noninteractive backend and retain full-precision values
in exported CSV tables.

Workflow
--------
Format the prompt and class summaries, draw Top-k and correlation figures, and
present published classifier results separately.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from esc.classification.embeddings import clean_class_name
from esc.classification.prompts import STRATEGY_DISPLAY_NAMES


def prompt_report(results_df: pd.DataFrame, TABLE_DIR: Path, FIG_DIR: Path) -> None:
    """Export the ten prompt accuracies and a formatted comparison figure.

    Parameters
    ----------
    results_df : DataFrame
        Accuracy and timing rows by prompt strategy.
    TABLE_DIR : Path
        Destination for the report tables.
    FIG_DIR : Path
        Destination for rendered figures.
    """
    prompt_table_df = results_df.copy()
    prompt_table_df["Prompt Strategy"] = prompt_table_df["strategy"].map(STRATEGY_DISPLAY_NAMES).fillna(prompt_table_df["strategy"])
    prompt_table_df["Top-1 Accuracy (%)"] = (prompt_table_df["top1_accuracy"] * 100).round(2)

    # Put baseline first, then remaining strategies from low to high accuracy, as used in the report.
    baseline_df = prompt_table_df[prompt_table_df["strategy"] == "class_only"]
    other_df = prompt_table_df[prompt_table_df["strategy"] != "class_only"].sort_values("Top-1 Accuracy (%)", ascending=True)
    prompt_table_display_df = pd.concat([baseline_df, other_df], ignore_index=True)
    prompt_table_display_df = prompt_table_display_df[["Prompt Strategy", "Top-1 Accuracy (%)"]]


    prompt_table_path = TABLE_DIR / "prompt_strategy_comparison_table.csv"
    prompt_table_display_df.to_csv(prompt_table_path, index=False)

    # Export as clean table image
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axis("off")

    plot_table = prompt_table_display_df.copy()
    plot_table["Top-1 Accuracy (%)"] = plot_table["Top-1 Accuracy (%)"].map(lambda x: f"{x:.2f}")

    table = ax.table(
        cellText=plot_table.values,
        colLabels=plot_table.columns,
        cellLoc="center",
        colLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.15, 1.25)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        if row == 0:
            cell.set_text_props(weight="bold")
        # Highlight baseline and best prompt
        if row > 0:
            strategy = prompt_table_display_df.iloc[row - 1]["Prompt Strategy"]
            if strategy == "Class Only (Baseline)" or strategy == "Audio Recording":
                cell.set_text_props(weight="bold")

    ax.set_title("Prompt Strategy vs Top-1 Accuracy", fontsize=13, weight="bold", pad=12)

    prompt_table_fig_path = FIG_DIR / "prompt_strategy_comparison_table.png"
    plt.savefig(prompt_table_fig_path, dpi=300, bbox_inches="tight")
    plt.close()




def classwise_report(classwise_df: pd.DataFrame, TABLE_DIR: Path, FIG_DIR: Path) -> None:
    """Export the ten lowest and highest class recalls. Break equal-score ties alphabetically.

    Parameters
    ----------
    classwise_df : DataFrame
        Per-class recall and sample counts for the selected prompt.
    TABLE_DIR : Path
        Destination for the report tables.
    FIG_DIR : Path
        Destination for rendered figures.
    """
    # Resolve equal-score ties consistently across pandas versions.
    lowest_df = classwise_df.sort_values(["accuracy_percent", "true_class"]).head(10).copy()
    highest_df = classwise_df.sort_values(["accuracy_percent", "true_class"], ascending=[False, True]).head(10).copy()

    lowest_display = pd.DataFrame({
        "Class": lowest_df["true_class"].apply(clean_class_name).str.title(),
        "Accuracy (%)": lowest_df["accuracy_percent"].round(2)
    })

    highest_display = pd.DataFrame({
        "Class": highest_df["true_class"].apply(clean_class_name).str.title(),
        "Accuracy (%)": highest_df["accuracy_percent"].round(2)
    })


    classwise_summary_path = TABLE_DIR / "classwise_lowest_highest_accuracy.csv"
    classwise_summary_df = pd.concat(
        [
            lowest_display.assign(Group="Lowest-performing"),
            highest_display.assign(Group="Highest-performing"),
        ],
        ignore_index=True
    )
    classwise_summary_df.to_csv(classwise_summary_path, index=False)

    # Side-by-side table image
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, df, title in zip(
        axes,
        [lowest_display, highest_display],
        ["Lowest Accuracy Classes", "Highest Accuracy Classes"]
    ):
        ax.axis("off")
        plot_df = df.copy()
        plot_df["Accuracy (%)"] = plot_df["Accuracy (%)"].map(lambda x: f"{x:.2f}")
        table = ax.table(
            cellText=plot_df.values,
            colLabels=plot_df.columns,
            cellLoc="center",
            colLoc="center",
            loc="center"
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1.05, 1.25)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("black")
            if row == 0:
                cell.set_text_props(weight="bold")
        ax.set_title(title, fontsize=11, weight="bold", pad=8)

    fig.suptitle("Class-wise Zero-Shot Performance", fontsize=13, weight="bold", y=1.03)
    classwise_fig_path = FIG_DIR / "classwise_accuracy_tables.png"
    plt.savefig(classwise_fig_path, dpi=300, bbox_inches="tight")
    plt.close()




def topk_report(topk_df: pd.DataFrame, FIG_DIR: Path) -> None:
    """Render the Top-k accuracy table and cumulative accuracy curve.

    Parameters
    ----------
    topk_df : DataFrame
        Cumulative recognition rates by rank.
    FIG_DIR : Path
        Destination for rendered figures.
    """
    # Table figure
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.axis("off")

    plot_table = topk_df[["Top-k", "Accuracy (%)"]].copy()
    plot_table["Accuracy (%)"] = plot_table["Accuracy (%)"].map(lambda x: f"{x:.2f}")

    table = ax.table(
        cellText=plot_table.values,
        colLabels=plot_table.columns,
        cellLoc="center",
        colLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.4)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        if row == 0:
            cell.set_text_props(weight="bold")

    ax.set_title("Top-k Accuracy of CLAP Zero-Shot Classification", fontsize=13, weight="bold", pad=12)

    topk_table_fig_path = FIG_DIR / "topk_accuracy_table.png"
    plt.savefig(topk_table_fig_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Line figure for optional presentation use
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(range(1, 11), topk_df["Accuracy (%)"], marker="o")
    ax.set_xlabel("k")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Top-k Accuracy")
    ax.set_xticks(range(1, 11))
    ax.grid(True, alpha=0.3)

    topk_line_fig_path = FIG_DIR / "topk_accuracy_line.png"
    plt.savefig(topk_line_fig_path, dpi=300, bbox_inches="tight")
    plt.close()




def audioset_report(merged: pd.DataFrame, summary: pd.DataFrame, figure_dir: Path) -> None:
    """Render the quality and log-coverage scatter plots with Pearson coefficients.

    Parameters
    ----------
    merged : DataFrame
        Class-level accuracy joined with AudioSet metadata.
    summary : DataFrame
        Correlation estimates for the joined class-level variables.
    figure_dir : Path
        Destination for generated figures.
    """
    for i, (x, label, slug) in enumerate([
        ("AudioSet Quality (%)", "AudioSet Quality (%)", "quality"),
        ("log10_AudioSet_Videos", "log10(AudioSet Videos)", "coverage"),
    ]):
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.scatter(merged[x], merged["accuracy_percent"])
        ax.set(xlabel=label, ylabel="ESC-50 Accuracy (%)",
               title=f"ESC-50 Accuracy vs AudioSet {slug.title()}\nPearson r = {summary.iloc[i]['Pearson r']:.3f}")
        ax.grid(True, alpha=0.3)
        fig.savefig(figure_dir / f"all50_esc50_accuracy_vs_audioset_{slug}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def published_report(best_accuracy: float, FIG_DIR: Path) -> None:
    """Present published ESC-50 results alongside the measured zero-shot accuracy; protocols differ.

    Parameters
    ----------
    best_accuracy : float
        Top-1 fraction in [0, 1] before conversion to percent.
    FIG_DIR : Path
        Destination for rendered figures.
    """
    clap_accuracy = best_accuracy * 100

    published_results = pd.DataFrame([
        {
            "Method": "BEATs",
            "Accuracy (%)": 98.61,
            "Model Type": "Supervised / fine-tuned",
            "Recomputed in this project": "No",
            "Source": "ESC-50 GitHub benchmark"
        },
        {
            "Method": "HTS-AT",
            "Accuracy (%)": 96.20,
            "Model Type": "Supervised / fine-tuned",
            "Recomputed in this project": "No",
            "Source": "ESC-50 GitHub benchmark"
        },
        {
            "Method": "AST",
            "Accuracy (%)": 95.30,
            "Model Type": "Supervised / fine-tuned",
            "Recomputed in this project": "No",
            "Source": "ESC-50 GitHub benchmark"
        },
        {
            "Method": "CLAP (ESC)",
            "Accuracy (%)": clap_accuracy,
            "Model Type": "Zero-shot",
            "Recomputed in this project": "Yes",
            "Source": "This project"
        }
    ])
    table_df = published_results[
        ["Method", "Model Type", "Accuracy (%)", "Recomputed in this project"]
    ].copy()

    # Round accuracy values to 2 decimal places
    table_df["Accuracy (%)"] = table_df["Accuracy (%)"].map(lambda x: f"{x:.2f}")

    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.axis("off")

    table = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        cellLoc="center",
        colLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)

    # Header styling
    for col in range(len(table_df.columns)):
        table[(0, col)].set_text_props(weight="bold")

    # Highlight CLAP row
    clap_row_index = table_df.index[table_df["Method"] == "CLAP (ESC)"][0] + 1
    for col in range(len(table_df.columns)):
        table[(clap_row_index, col)].set_text_props(weight="bold")

    plt.title(
        "Comparison with Published ESC-50 Classifiers",
        fontsize=14,
        fontweight="bold",
        pad=12
    )

    plt.tight_layout()

    fig_path = FIG_DIR / "published_classifier_comparison_table.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()


