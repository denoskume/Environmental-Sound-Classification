"""Exercise live and cached CLAP inference on five recordings.

Usage
-----
    python scripts/check_model.py

Inputs
------
Run from the repository root. The script needs model dependencies, reference
predictions and network access for missing recordings and weights.

Workflow
--------
Use one recording per selected class and all candidate labels. Compare
cached and uncached rankings and check live predictions against the
benchmark path. Five clips test execution consistency only.

Outputs
-------
Save WAV inputs, predictions, live_predictions.csv and report.json under
model-check. Rankings must match and score discrepancies must stay within
1e-6.
"""
from pathlib import Path
import json
import urllib.request
import numpy as np
import pandas as pd
from esc.config import REFERENCE_DIR
from esc.classification.prompts import PROMPT_TEMPLATES
from esc.classification.inference import evaluate_template
from esc.classification.live import classify_audio
from esc.evaluation.benchmark import benchmark
from esc.models.clap import load_model, resolve_checkpoint, provenance, file_sha256

def main() -> None:
    """Compare execution modes and preserve the inputs for the live application
    checks.

    Notes
    -----
    Save WAV inputs, predictions, live_predictions.csv and report.json under
    model-check. Rankings must match and score discrepancies must stay within
    1e-6.
    """
    directory = Path("model-check")
    directory.mkdir(exist_ok=True)
    reference = pd.read_csv(REFERENCE_DIR / "predictions_best_prompt.csv")
    samples = reference[reference.true_class.isin(["dog", "cat", "insects", "wind", "footsteps"])].groupby("true_class", sort=True).head(1)
    assert len(samples) == 5
    classes = sorted(reference.true_class.unique())
    for name in samples.filename:
        path = directory / name
        if not path.exists():
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/karoldvl/ESC-50/master/audio/{name}", path)
    checkpoint = resolve_checkpoint()
    model, device = load_model(checkpoint)
    info = provenance(checkpoint, device)
    info["audio_sha256"] = {name: file_sha256(directory / name) for name in samples.filename}
    meta = samples[["filename", "true_class"]].rename(columns={"true_class": "category"})
    result = evaluate_template(model, meta, classes, PROMPT_TEMPLATES["audio_recording"], "audio_recording", device, directory)
    pred = result["predictions"]
    expected = samples.set_index("filename").loc[pred.filename]
    score_columns = [f"top{i}_similarity" for i in range(1, 11)]
    rank_columns = [f"top{i}_class" for i in range(1, 11)]
    scores = pred[score_columns].to_numpy()
    assert len(pred) == 5 and pred.filename.is_unique
    assert np.isfinite(scores).all() and (np.abs(scores) <= 1 + 1e-6).all()
    assert (np.diff(scores, axis=1) <= 0).all()
    assert pred[rank_columns].apply(lambda row: len(set(row)) == 10 and set(row) <= set(classes), axis=1).all()
    assert pred.predicted_class.eq(pred.top1_class).all()
    info["samples"] = len(pred)
    info["top1_matches_reference"] = int((pred.predicted_class.to_numpy() == expected.predicted_class.to_numpy()).sum())
    info["top10_rankings_match_reference"] = int((pred[rank_columns].to_numpy() == expected[rank_columns].to_numpy()).all(axis=1).sum())
    info["maximum_similarity_difference"] = float(np.abs(scores - expected[score_columns].to_numpy()).max())
    pred.to_csv(directory / "predictions.csv", index=False)
    (directory / "report.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    # Compare both execution modes on identical clips and all ten prompts.
    uncached_timing, cached_timing = {}, {}
    _, uncached = benchmark(model, meta, classes, device, directory, timing=uncached_timing)
    _, cached = benchmark(model, meta, classes, device, directory, cached=True, timing=cached_timing)
    comparisons = {}
    for strategy in PROMPT_TEMPLATES:
        a, b = uncached[strategy], cached[strategy]
        error = float(np.abs(a[score_columns].to_numpy() - b[score_columns].to_numpy()).max())
        ranks_match = bool(a[rank_columns].equals(b[rank_columns]))
        comparisons[strategy] = {"rankings_match": ranks_match, "max_score_delta": error}
    # Exercise the exact function used by the interactive application.
    live = classify_audio(model, device,
                          [(name, (directory / name).read_bytes()) for name in samples.filename],
                          classes, list(PROMPT_TEMPLATES))
    assert len(live) == 500
    live_matches = {}
    for key in PROMPT_TEMPLATES:
        selected = live[live.strategy.eq(key)]
        expected_live = cached[key]
        live_labels = selected.predicted_class.to_numpy().reshape(-1, 10)
        live_scores = selected.similarity.to_numpy().reshape(-1, 10)
        equal_labels = bool(np.array_equal(live_labels, expected_live[rank_columns].to_numpy()))
        maximum_delta = float(np.abs(live_scores - expected_live[score_columns].to_numpy()).max())
        assert equal_labels and maximum_delta <= 1e-6
        live_matches[key] = {"rankings_match": equal_labels, "max_score_delta": maximum_delta}
    live.to_csv(directory / "live_predictions.csv", index=False)
    info["live_validation"] = {"predictions": len(live), "strategies": live_matches}
    info["cache_validation"] = {"uncached": uncached_timing, "cached": cached_timing,
                                "comparisons": comparisons}
    (directory / "report.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    assert all(v["rankings_match"] and v["max_score_delta"] <= 1e-6 for v in comparisons.values()), "Cached predictions differ"


if __name__ == "__main__":
    main()
