"""Check ranking and similarity agreement on identical inputs."""
from esc.config import REFERENCE_DIR
from esc.evaluation.verification import compare_run


def test_identical_reference_comparison():
    """Comparing the reference with itself must preserve every rank and score."""
    report = compare_run(REFERENCE_DIR)
    assert report["prompt_accuracies_match"]
    assert report["top1_labels_match"] == 2000
    assert report["top10_rankings_match"] == 2000
    assert report["maximum_similarity_difference"] == 0
    assert report["similarities_within_tolerance"]
