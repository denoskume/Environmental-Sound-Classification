"""Explain differences between new and recorded audio rankings.

Usage
-----
    python scripts/diagnose_inference.py --run FULL_RUN --output diagnostics

Inputs
------
Use --run for a full run with run.json and
tables/predictions_audio_recording.csv. Set --output to a separate
diagnostic directory.

Workflow
--------
Align the audio_recording predictions by filename. Report a changed label at
any rank or an absolute cosine score difference above 1e-6. Compute
cumulative accuracy changes in percentage points.

Outputs
-------
Write rank_score_differences.csv and report.json. The report retains the
source benchmark ID and the candidate run metadata.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from esc.config import REFERENCE_DIR
from esc.evaluation.verification import compare_run
from esc.evaluation.metrics import topk_accuracy


def diagnose(run: Path, destination: Path) -> None:
    """Compare each rank with the recorded audio_recording predictions.

    Parameters
    ----------
    run : Path
        Candidate run containing run.json and its prediction tables.
    destination : Path
        Directory created for the CSV differences and JSON report.

    Notes
    -----
    Score deltas are candidate minus reference. A class change is reported
    even when the cosine scores differ by less than the tolerance.
    """
    destination.mkdir(parents=True, exist_ok=True)
    report = compare_run(run)
    a = pd.read_csv(run / "tables/predictions_audio_recording.csv").set_index("filename")
    b = pd.read_csv(REFERENCE_DIR / "predictions_best_prompt.csv").set_index("filename")
    # Clip order can differ between runs even when their rankings agree.
    a = a.reindex(b.index)
    ranks = [f"top{i}_class" for i in range(1, 11)]
    scores = [f"top{i}_similarity" for i in range(1, 11)]
    differences = []
    for filename in b.index:
        for i, (rank, score) in enumerate(zip(ranks, scores), 1):
            delta = float(a.at[filename, score] - b.at[filename, score])
            if a.at[filename, rank] != b.at[filename, rank] or abs(delta) > 1e-6:
                differences.append({
                    "filename": filename, "rank": i, "recorded_class": b.at[filename, rank],
                    "new_class": a.at[filename, rank], "recorded_score": float(b.at[filename, score]),
                    "new_score": float(a.at[filename, score]), "score_delta": delta,
                })
    diff = pd.DataFrame(differences, columns=["filename", "rank", "recorded_class", "new_class",
                                               "recorded_score", "new_score", "score_delta"])
    diff.to_csv(destination / "rank_score_differences.csv", index=False)
    report["rank_changes"] = diff.loc[diff.recorded_class.ne(diff.new_class)].to_dict("records")
    report["score_cells_outside_tolerance"] = int(diff.score_delta.abs().gt(1e-6).sum())
    report["topk_accuracy_deltas_pp"] = (topk_accuracy(a)["Accuracy (%)"] - topk_accuracy(b)["Accuracy (%)"]).tolist()
    report["run_provenance"] = json.loads((run / "run.json").read_text())
    report["source_run_id"] = 48870092016
    (destination / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None,
        epilog="Example: python scripts/diagnose_inference.py --run FULL_RUN --output diagnostics",
    )
    parser.add_argument("--run", type=Path, required=True, help="Full inference directory with prediction tables.")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the CSV differences and JSON report.")
    args = parser.parse_args()
    diagnose(args.run, args.output)
