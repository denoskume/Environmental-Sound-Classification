"""Scientific regression checks for ranked audio predictions.

Problem
-------
Confirm that implementation changes preserve sample inventories, ranking
integrity and reference metrics.

Approach
--------
Check class labels, score bounds and margins; compare metrics and prediction
ranks against stored evidence at explicit numerical tolerances.

Workflow
--------
Validate the reference tables, compare inference runs, audit all ten
prediction files and report differences without changing the evidence.
"""
from pathlib import Path
from collections.abc import Iterable

import numpy as np
import pandas as pd
from esc.config import REFERENCE_DIR, AUDIOSET_METADATA
from esc.classification.prompts import PROMPT_TEMPLATES
from esc.evaluation.metrics import classwise_accuracy, topk_accuracy
from esc.evaluation.correlation import correlate


def validate_predictions(predictions: pd.DataFrame, canonical_classes: Iterable[str]) -> float:
    """Validate a complete ranked ESC-50 prediction table.

    Parameters
    ----------
    predictions : DataFrame
        2,000 labeled clips with ten ranked classes and similarity scores.
    canonical_classes : iterable of str
        The 50 valid class identifiers.

    Returns
    -------
    float
        Top-1 accuracy as a fraction.

    Raises
    ------
    ValueError
        If labels, sample counts, scores, ranks or margins are inconsistent.
    """
    p = predictions
    classes = set(canonical_classes)
    ranks = [f"top{i}_class" for i in range(1, 11)]
    scores = [f"top{i}_similarity" for i in range(1, 11)]
    if len(p) != 2000 or not p.filename.is_unique or len(classes) != 50:
        raise ValueError("Invalid sample or class count")
    if set(p.true_class) != classes or not p.groupby("true_class").size().eq(40).all():
        raise ValueError("Invalid ground-truth class inventory")
    if not p[ranks].isin(classes).all().all() or not p[ranks].nunique(axis=1).eq(10).all():
        raise ValueError("Invalid or repeated ranked class")
    v = p[scores].to_numpy(dtype=float)
    if not np.isfinite(v).all() or (np.abs(v) > 1 + 1e-6).any() or (np.diff(v, axis=1) > 0).any():
        raise ValueError("Invalid ranked cosine scores")
    if not p.predicted_class.eq(p.top1_class).all() or not p.correct.eq(p.true_class.eq(p.predicted_class)).all():
        raise ValueError("Inconsistent predicted labels")
    for a, b in [(p.top1_similarity, v[:, 0]), (p.top2_similarity, v[:, 1]),
                 (p.margin, v[:, 0] - v[:, 1])]:
        if not np.allclose(a, b, atol=1e-12, rtol=0):
            raise ValueError("Inconsistent score or margin")
    return float(p.correct.mean())


def verify(directory: Path = REFERENCE_DIR) -> dict:
    """Recalculate and check the recorded evaluation metrics against their saved tables.

    Parameters
    ----------
    directory : Path
        Directory containing the recorded prediction and metric CSV files.

    Returns
    -------
    dict
        Sample, class and strategy counts, correct predictions and Top-1
        fraction.
    """
    load = lambda name: pd.read_csv(directory / f"{name}.csv")
    pred = load("predictions_best_prompt")
    results = load("prompt_accuracy_results")
    canonical = load("esc50_class_list")["class"]
    validate_predictions(pred, canonical)
    assert np.isfinite(results.top1_accuracy).all() and results.top1_accuracy.between(0, 1).all()
    assert len(pred) == 2000 and pred.filename.is_unique
    assert pred.true_class.nunique() == 50
    assert pred.groupby("true_class").size().eq(40).all()
    assert pred.correct.eq(pred.true_class.eq(pred.predicted_class)).all()
    assert pred.predicted_class.eq(pred.top1_class).all()
    assert len(results) == 10 and dict(zip(results.strategy, results.template)) == PROMPT_TEMPLATES
    assert results.top1_accuracy.is_monotonic_decreasing
    assert np.isclose(results.iloc[0].top1_accuracy, pred.correct.mean(), atol=1e-12)
    assert np.isclose(pred.correct.mean(), 0.9115, atol=1e-12)
    assert np.isclose(results.loc[results.strategy == "class_only", "top1_accuracy"].iloc[0], 0.8305, atol=1e-12)
    assert np.allclose(pred.margin, pred.top1_similarity - pred.top2_similarity, atol=1e-12)
    cls = classwise_accuracy(pred)
    topk = topk_accuracy(pred)
    pd.testing.assert_frame_equal(cls.sort_values("true_class").reset_index(drop=True), load("classwise_accuracy").sort_values("true_class").reset_index(drop=True), check_exact=False, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(topk, load("topk_accuracy"), check_exact=False, atol=1e-12, rtol=0)
    assert len(topk) == 10 and topk.Accuracy.between(0, 1).all()
    assert topk.Accuracy.is_monotonic_increasing
    merged, corr = correlate(cls, AUDIOSET_METADATA)
    pd.testing.assert_frame_equal(corr, load("audioset_all50_correlation_summary"), check_exact=False, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(merged.sort_values("true_class").reset_index(drop=True), load("audioset_all50_metadata_vs_esc50_accuracy").sort_values("true_class").reset_index(drop=True), check_exact=False, atol=1e-12, rtol=0)
    return {"samples": len(pred), "correct": int(pred.correct.sum()), "strategies": len(results), "classes": len(cls), "top1": pred.correct.mean()}


def compare_run(directory: Path, reference: Path = REFERENCE_DIR, score_atol: float = 1e-6) -> dict:
    """Compare a fresh inference run against the recorded experiment.

    Parameters
    ----------
    directory : Path
        Run directory or its table directory.
    reference : Path, optional
        Directory containing the reference prediction tables.
    score_atol : float, optional
        Absolute tolerance for cosine scores.

    Returns
    -------
    dict
        Prompt-accuracy deltas, Top-1 and Top-10 label agreement, and
        maximum absolute score difference with the tolerance result.
    """
    directory = directory / "tables" if (directory / "tables").is_dir() else directory
    expected = pd.read_csv(reference / "prompt_accuracy_results.csv").set_index("strategy")
    actual = pd.read_csv(directory / "prompt_accuracy_results.csv").set_index("strategy")
    if not expected.index.is_unique or not actual.index.is_unique or set(expected.index) != set(actual.index):
        raise ValueError("Prompt strategy identifiers differ")
    actual = actual.reindex(expected.index)
    if not actual.template.eq(expected.template).all():
        raise ValueError("Prompt templates differ")
    deltas = actual.top1_accuracy - expected.top1_accuracy
    best_strategy = expected.top1_accuracy.idxmax()
    prediction_path = directory / f"predictions_{best_strategy}.csv"
    if not prediction_path.exists():
        if actual.top1_accuracy.idxmax() != best_strategy:
            raise ValueError("Reference strategy predictions unavailable")
        prediction_path = directory / "predictions_best_prompt.csv"
    a = pd.read_csv(prediction_path).set_index("filename")
    b = pd.read_csv(reference / "predictions_best_prompt.csv").set_index("filename")
    if not a.index.is_unique or not b.index.is_unique or set(a.index) != set(b.index):
        raise ValueError("Prediction filenames differ")
    a = a.reindex(b.index)
    if not a.true_class.eq(b.true_class).all():
        raise ValueError("Ground-truth labels differ")
    ranks = [f"top{i}_class" for i in range(1, 11)]
    scores = [f"top{i}_similarity" for i in range(1, 11)]
    if not a.predicted_class.eq(a.top1_class).all() or not a.correct.eq(a.true_class.eq(a.predicted_class)).all():
        raise ValueError("Inconsistent predictions")
    rank_match = a[ranks].eq(b[ranks]).all(axis=1)
    errors = np.abs(a[scores].to_numpy() - b[scores].to_numpy())
    return {
        "samples": len(b),
        "prompt_accuracy_deltas_pp": {k: float(v * 100) for k, v in deltas.items()},
        "prompt_accuracies_match": bool(np.allclose(deltas, 0, atol=1e-12, rtol=0)),
        "top1_labels_match": int(a.predicted_class.eq(b.predicted_class).sum()),
        "top10_rankings_match": int(rank_match.sum()),
        "maximum_similarity_difference": float(errors.max()),
        "similarities_within_tolerance": bool(np.isfinite(errors).all() and (errors <= score_atol).all()),
        "score_atol": score_atol,
    }


def audit_full_run(directory: Path, reference: Path = REFERENCE_DIR) -> dict:
    """Audit the ten complete prediction files and their reported accuracies against the reference metrics.

    Parameters
    ----------
    directory : Path
        Run root or table directory containing predictions for every strategy.
    reference : Path, optional
        Reference tables used to check labels, strategies and accuracy.

    Returns
    -------
    dict
        Verified strategy counts, prediction counts, individual accuracies and
        comparison.

    Raises
    ------
    ValueError
        Templates, clip inventories or accuracies disagree.
    """
    root = directory / "tables" if (directory / "tables").is_dir() else directory
    canonical = pd.read_csv(reference / "esc50_class_list.csv")["class"]
    baseline = pd.read_csv(reference / "predictions_best_prompt.csv").set_index("filename")
    expected = pd.read_csv(reference / "prompt_accuracy_results.csv").set_index("strategy")
    results = pd.read_csv(root / "prompt_accuracy_results.csv").set_index("strategy")
    if not results.index.is_unique or set(results.index) != set(PROMPT_TEMPLATES):
        raise ValueError("Missing or repeated prompt strategy")
    if dict(results.template) != PROMPT_TEMPLATES:
        raise ValueError("Prompt templates differ")
    verified = {}
    for strategy in PROMPT_TEMPLATES:
        p = pd.read_csv(root / f"predictions_{strategy}.csv")
        accuracy = validate_predictions(p, canonical)
        indexed = p.set_index("filename")
        if set(indexed.index) != set(baseline.index) or not indexed.reindex(baseline.index).true_class.eq(baseline.true_class).all():
            raise ValueError(f"{strategy}: sample inventory differs")
        if not np.isclose(accuracy, results.at[strategy, "top1_accuracy"], atol=1e-12, rtol=0):
            raise ValueError(f"{strategy}: reported accuracy is inconsistent")
        if not np.isclose(accuracy, expected.at[strategy, "top1_accuracy"], atol=1e-12, rtol=0):
            raise ValueError(f"{strategy}: reference accuracy differs")
        verified[strategy] = accuracy
    best_strategy = results.top1_accuracy.idxmax()
    best = pd.read_csv(root / f"predictions_{best_strategy}.csv")
    pd.testing.assert_frame_equal(best, pd.read_csv(root / "predictions_best_prompt.csv"))
    pd.testing.assert_frame_equal(topk_accuracy(best), pd.read_csv(reference / "topk_accuracy.csv"),
                                  check_exact=False, atol=1e-12, rtol=0)
    return {"strategies": len(verified), "predictions_checked": len(verified) * len(baseline),
            "accuracies": verified, "comparison": compare_run(directory, reference)}
