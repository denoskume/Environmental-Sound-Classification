"""Check prompt rendering and cumulative retrieval accuracy."""
import pandas as pd
from esc.evaluation.metrics import classwise_accuracy, topk_accuracy
from esc.classification.prompts import PROMPT_TEMPLATES
from esc.classification.embeddings import clean_class_name


def test_prompts():
    """Check template coverage and the conversion of class names to text."""
    assert len(PROMPT_TEMPLATES) == 10
    assert PROMPT_TEMPLATES["audio_recording"].format(clean_class_name("car_horn")) == "an audio recording of car horn"


def test_topk():
    """Check cumulative retrieval accuracy on a small ranking example."""
    pred = pd.DataFrame({"true_class": ["dog", "cat"], "correct": [True, False], "top1_class": ["dog", "dog"], "top2_class": ["cat", "cat"]})
    assert topk_accuracy(pred, 2).Accuracy.tolist() == [0.5, 1.0]
    assert classwise_accuracy(pred).correct.sum() == 1
