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
