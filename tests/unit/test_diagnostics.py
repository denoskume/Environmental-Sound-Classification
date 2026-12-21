"""Reconcile grouped metrics with the ESC-50 inventory."""
import pandas as pd
import numpy as np
from esc.config import REFERENCE_DIR
from esc.evaluation.diagnostics import (annotate, grouped_accuracy, class_metrics,
                                        rank_distribution, error_pairs, margin_curve)


def test_diagnostics():
    """Reconcile family and fold counts with recorded error and rank totals."""
    p = annotate(pd.read_csv(REFERENCE_DIR / "predictions_best_prompt.csv"))
    assert grouped_accuracy(p, "family").samples.tolist() == [400] * 5
    assert grouped_accuracy(p, "fold").samples.tolist() == [400] * 5
    assert error_pairs(p).clips.sum() == 177
    ranks = rank_distribution(p)
    assert ranks.clips.sum() == 2000
    assert ranks.clips.iloc[0] == 1823
    assert ranks.clips.iloc[-1] == 9
    m = class_metrics(p)
    assert len(m) == 50 and np.isclose(m.recall.mean(), .9115)
    assert m.f1.between(0, 1).all()
    curve = margin_curve(p)
    assert np.isclose(curve.coverage.iloc[-1], 1)
    assert np.isclose(curve.accuracy.iloc[-1], .9115)
