"""Scientific result export and figure generation.

Problem
-------
Each execution must produce inspectable evidence without overwriting reference
tables.

Approach
--------
Compute metrics once from ranked predictions and pass them to table and
visualization exporters.

Workflow
--------
Create output directories, calculate class and Top-k metrics, correlate
metadata, export diagnostic tables and figures.
"""
from pathlib import Path
import pandas as pd

from esc.config import AUDIOSET_METADATA
from esc.reporting.charts import export_charts
from esc.evaluation.metrics import classwise_accuracy, topk_accuracy, summary
from esc.evaluation.correlation import correlate
from esc.evaluation.diagnostics import (annotate, grouped_accuracy, error_pairs,
                                        class_metrics, rank_distribution, margin_curve)
from esc.reporting.visualization import prompt_report, classwise_report, topk_report, audioset_report, published_report


def export_reports(results: pd.DataFrame, predictions: pd.DataFrame, output_dir: Path) -> None:
    """Persist all evaluation tables and static figures for one run in the supplied directory.

    Parameters
    ----------
    results : DataFrame
        Strategies sorted by descending Top-1 fraction, including class_only.
    predictions : DataFrame
        Best prompt results with filenames, labels, ranks and similarity scores.
    output_dir : Path
        Run directory for tables and generated artifacts.
    """
    tables, figures = output_dir / "tables", output_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    cls = classwise_accuracy(predictions)
    topk = topk_accuracy(predictions)
    merged, corr = correlate(cls, AUDIOSET_METADATA)
    data = annotate(predictions)
    for name, table in {
        "prompt_accuracy_results": results,
        "predictions_best_prompt": predictions,
        "classwise_accuracy": cls,
        "topk_accuracy": topk,
        "audioset_all50_metadata_vs_esc50_accuracy": merged,
        "audioset_all50_correlation_summary": corr,
        "results_summary": summary(results, topk),
        "family_accuracy": grouped_accuracy(data, "family"),
        "fold_accuracy": grouped_accuracy(data, "fold").sort_values("fold"),
        "error_pairs": error_pairs(data),
        "class_metrics": class_metrics(data),
        "rank_distribution": rank_distribution(data),
        "margin_coverage": margin_curve(data),
    }.items():
        table.to_csv(tables / f"{name}.csv", index=False)
    prompt_report(results, tables, figures)
    classwise_report(cls, tables, figures)
    topk_report(topk, figures)
    audioset_report(merged, corr, figures)
    published_report(results.iloc[0].top1_accuracy, figures)

    export_charts(results, predictions, cls, topk, merged, corr, output_dir / 'charts')
