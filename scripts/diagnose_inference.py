"""Inspect recorded-versus-fresh prediction differences without modifying either run."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from esc.config import REFERENCE_DIR
from esc.evaluation.verification import compare_run
from esc.evaluation.metrics import topk_accuracy


def diagnose(run: Path, destination: Path) -> None:
    """Export changed ranks, score differences and run provenance without altering either input."""
    destination.mkdir(parents=True, exist_ok=True)
    report = compare_run(run)
    a = pd.read_csv(run / "tables/predictions_audio_recording.csv").set_index("filename")
    b = pd.read_csv(REFERENCE_DIR / "predictions_best_prompt.csv").set_index("filename")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.run, args.output)
