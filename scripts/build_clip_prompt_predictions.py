"""Build the dashboard table from a complete prompt benchmark.

Usage
-----
    python scripts/build_clip_prompt_predictions.py --run FULL_RUN

Inputs
------
Pass --run with a full inference directory containing
tables/predictions_<strategy>.csv for every template. The report embeds the
original benchmark identifiers and is intended for that source run.

Workflow
--------
Align each strategy by filename, validate labels and cosine scores, then
recompute accuracy from the predicted classes. Only a complete 2,000 by 10
matrix can be exported.

Outputs
-------
This command replaces reference/tables/clip_prompt_predictions.csv and
reference/validation/clip_prompt_predictions.json. The report records hashes
of the input tables.
"""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from esc.classification.prompts import PROMPT_TEMPLATES
from esc.config import REFERENCE_DIR


def build(run: Path, destination: Path, report: Path) -> None:
    """Validate the full prompt matrix before replacing the reference files.

    Parameters
    ----------
    run : Path
        Inference root with one predictions CSV per strategy under tables.
    destination : Path
        CSV destination for one row per filename and prompt strategy.
    report : Path
        JSON destination for inventory counts and input digests.

    Raises
    ------
    ValueError
        Clip identifiers, labels, accuracy, cosine bounds or matrix coverage fail
        validation.

    Notes
    -----
    The caller supplies existing parent directories. The two output files
    are written only after all strategies pass the checks.
    """
    reference = pd.read_csv(REFERENCE_DIR / "predictions_best_prompt.csv")
    expected = pd.read_csv(REFERENCE_DIR / "prompt_accuracy_results.csv").set_index("strategy")
    columns = ["filename", "true_class", "predicted_class", "correct", "top1_similarity"]
    frames = []
    hashes = {}
    for strategy in PROMPT_TEMPLATES:
        path = run / "tables" / f"predictions_{strategy}.csv"
        frame = pd.read_csv(path)[columns].copy()
        if len(frame) != 2000 or not frame.filename.is_unique:
            raise ValueError(f"Invalid inventory: {strategy}")
        aligned = frame.set_index("filename").reindex(reference.filename)
        if not aligned.true_class.reset_index(drop=True).equals(reference.true_class):
            raise ValueError(f"Label mismatch: {strategy}")
        # Recompute correctness so a stale flag cannot validate the export.
        correct = frame.predicted_class.eq(frame.true_class)
        if not correct.equals(frame.correct) or not np.isclose(correct.mean(), expected.loc[strategy, "top1_accuracy"]):
            raise ValueError(f"Accuracy mismatch: {strategy}")
        if not frame.predicted_class.isin(reference.true_class.unique()).all():
            raise ValueError(f"Unknown predicted class: {strategy}")
        if not np.isfinite(frame.top1_similarity).all() or not frame.top1_similarity.between(-1, 1).all():
            raise ValueError(f"Invalid similarity: {strategy}")
        frame.insert(1, "strategy", strategy)
        frames.append(frame)
        hashes[strategy] = sha256(path.read_bytes()).hexdigest()
    result = pd.concat(frames, ignore_index=True).sort_values(["filename", "strategy"])
    if len(result) != 20000 or result.duplicated(["filename", "strategy"]).any():
        raise ValueError("Incomplete prompt prediction matrix")
    result.to_csv(destination, index=False)
    report.write_text(json.dumps({
        "source_run": 48870092016,
        "source_artifact": 16568210684,
        "clips": 2000, "strategies": 10, "rows": len(result),
        "all_recorded_prompt_accuracies_match": True,
        "source_sha256": hashes,
        "output_sha256": sha256(destination.read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None,
        epilog="Example: python scripts/build_clip_prompt_predictions.py --run FULL_RUN",
    )
    parser.add_argument("--run", type=Path, required=True, help="Full inference directory with prediction tables.")
    args = parser.parse_args()
    build(args.run, REFERENCE_DIR / "clip_prompt_predictions.csv",
          REFERENCE_DIR.parent / "validation" / "clip_prompt_predictions.json")
