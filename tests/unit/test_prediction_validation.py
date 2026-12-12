import pandas as pd
import pytest
from esc.config import REFERENCE_DIR
from esc.evaluation.verification import validate_predictions

@pytest.fixture
def evidence():
    return (pd.read_csv(REFERENCE_DIR / "predictions_best_prompt.csv"),
            pd.read_csv(REFERENCE_DIR / "esc50_class_list.csv")["class"])

def test_complete_predictions(evidence):
    p, classes = evidence
    assert validate_predictions(p, classes) == .9115

@pytest.mark.parametrize("column,value", [
    ("top1_class", "unknown"),
    ("top10_similarity", float("nan")),
    ("top2_class", "unknown"),
    ("margin", 999),
    ("correct", False),
])
def test_invalid_predictions_rejected(evidence, column, value):
    p, classes = evidence
    i = p.index[p.correct][0]
    p.loc[i, column] = value
    with pytest.raises(ValueError):
        validate_predictions(p, classes)
