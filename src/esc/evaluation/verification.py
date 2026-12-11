"""Verify the stored scientific results without rerunning CLAP."""
import numpy as np
import pandas as pd
from esc.config import REFERENCE_DIR, AUDIOSET_METADATA
from esc.classification.prompts import PROMPT_TEMPLATES
from esc.evaluation.metrics import classwise_accuracy, topk_accuracy
from esc.evaluation.correlation import correlate


def verify(directory=REFERENCE_DIR):
    load = lambda name: pd.read_csv(directory / f"{name}.csv")
    pred = load("predictions_best_prompt")
    results = load("prompt_accuracy_results")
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
    assert topk.Accuracy.is_monotonic_increasing
    merged, corr = correlate(cls, AUDIOSET_METADATA)
    pd.testing.assert_frame_equal(corr, load("audioset_all50_correlation_summary"), check_exact=False, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(merged.sort_values("true_class").reset_index(drop=True), load("audioset_all50_metadata_vs_esc50_accuracy").sort_values("true_class").reset_index(drop=True), check_exact=False, atol=1e-12, rtol=0)
    return {"samples": len(pred), "correct": int(pred.correct.sum()), "strategies": len(results), "classes": len(cls), "top1": pred.correct.mean()}


def compare_run(directory, reference=REFERENCE_DIR, score_atol=1e-6):
    """Compare a fresh inference run against the recorded experiment."""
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
