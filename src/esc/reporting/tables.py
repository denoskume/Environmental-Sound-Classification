"""Build tables and figures from measured or recorded predictions."""
from esc.config import AUDIOSET_METADATA
from esc.reporting.charts import export_charts
from esc.evaluation.metrics import classwise_accuracy, topk_accuracy, summary
from esc.evaluation.correlation import correlate
from esc.reporting.visualization import prompt_report, classwise_report, topk_report, audioset_report, published_report


def export_reports(results, predictions, output_dir):
    tables, figures = output_dir / "tables", output_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    cls = classwise_accuracy(predictions)
    topk = topk_accuracy(predictions)
    merged, corr = correlate(cls, AUDIOSET_METADATA)
    for name, table in {
        "prompt_accuracy_results": results,
        "predictions_best_prompt": predictions,
        "classwise_accuracy": cls,
        "topk_accuracy": topk,
        "audioset_all50_metadata_vs_esc50_accuracy": merged,
        "audioset_all50_correlation_summary": corr,
        "results_summary": summary(results, topk),
    }.items():
        table.to_csv(tables / f"{name}.csv", index=False)
    prompt_report(results, tables, figures)
    classwise_report(cls, tables, figures)
    topk_report(topk, figures)
    audioset_report(merged, corr, figures)
    published_report(results.iloc[0].top1_accuracy, figures)

    export_charts(results, predictions, cls, topk, merged, corr, output_dir / 'charts')
