"""End-to-end environmental sound classification.

Problem
-------
Organize a repeatable study of prompt effects, class recognition and
audio-text similarity.

Approach
--------
Separate dataset validation, pretrained inference, metric evaluation and
reporting.  Support both recorded-result analysis and full model execution.

Workflow
--------
1. Locate and validate the ESC-50 dataset or load recorded predictions.
2. For fresh inference, load CLAP and record checkpoint and environment provenance.
3. For fresh inference, evaluate ten prompts with optional audio embedding reuse.
4. Validate per-clip rankings and calculate performance metrics.
5. Export tables, figures, diagnostic evidence and run metadata.
Each execution writes to a separate directory; reference results remain unchanged.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import pandas as pd
from esc.config import ROOT, DATA_DIR, REFERENCE_DIR, TOP_K
from esc.data.download import download_dataset
from esc.data.loader import load_dataset
from esc.evaluation.benchmark import benchmark
from esc.evaluation.verification import validate_predictions
from esc.reporting.tables import export_reports


def run(*, recorded: bool = False, dataset: Path | None = None,
        checkpoint: Path | None = None, output_dir: Path | None = None,
        cached: bool = False) -> Path:
    """Execute the complete classification or reporting workflow.

    Parameters
    ----------
    recorded : bool, optional
        Rebuild the reports from saved predictions without loading CLAP.
    dataset : Path, optional
        Existing ESC-50 root; download the dataset if omitted.
    checkpoint : Path, optional
        Local CLAP checkpoint; use the verified default if omitted.
    output_dir : Path, optional
        New directory for this execution.
    cached : bool, optional
        Reuse audio embeddings in the inference benchmark.

    Returns
    -------
    Path
        Directory containing the run metadata, tables and figures.

    Raises
    ------
    ValueError
        If cache mode is requested for recorded-result reporting.
    FileExistsError
        If the selected output directory already exists.
    """
    if recorded and cached:
        raise ValueError('Caching applies only to model inference')
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = ROOT / "outputs" / "runs" / stamp
    output_dir = Path(output_dir)
    # A new run must not overwrite previously exported measurements.
    output_dir.mkdir(parents=True, exist_ok=False)
    run_info = {}
    # Reporting can be reproduced without importing the heavyweight model.
    if recorded:
        results = pd.read_csv(REFERENCE_DIR / "prompt_accuracy_results.csv")
        predictions = pd.read_csv(REFERENCE_DIR / "predictions_best_prompt.csv")
        for name in ("esc50_metadata_preview.csv", "esc50_class_list.csv"):
            (output_dir / "tables").mkdir(exist_ok=True)
            (output_dir / "tables" / name).write_bytes((REFERENCE_DIR / name).read_bytes())
        mode = "recorded_predictions"
    else:
        from esc.models.clap import load_model, resolve_checkpoint, provenance, file_sha256
        folder = Path(dataset) if dataset else download_dataset(DATA_DIR)
        meta, classes, audio = load_dataset(folder)
        checkpoint = resolve_checkpoint(checkpoint)
        model, device = load_model(checkpoint)
        run_info = provenance(checkpoint, device)
        run_info['metadata_sha256'] = file_sha256(folder / 'meta/esc50.csv')
        timing = {}
        results, all_predictions = benchmark(model, meta, classes, device, audio, TOP_K,
                                             cached=cached, timing=timing)
        run_info['benchmark'] = timing
        predictions = all_predictions[results.iloc[0].strategy]
        (output_dir / "tables").mkdir(exist_ok=True)
        meta.head(20).to_csv(output_dir / "tables/esc50_metadata_preview.csv", index=False)
        pd.DataFrame({"class": classes}).to_csv(output_dir / "tables/esc50_class_list.csv", index=False)
        # Keep each strategy's evidence for future exact comparisons.
        for strategy, table in all_predictions.items():
            validate_predictions(table, classes)
            table.to_csv(output_dir / "tables" / f"predictions_{strategy}.csv", index=False)
        mode = "model_inference"
    export_reports(results, predictions, output_dir)
    (output_dir / "run.json").write_text(json.dumps({"mode": mode, **run_info}, indent=2), encoding="utf-8")
    print(f"Results: {output_dir}")
    return output_dir
