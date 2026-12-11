from esc.evaluation.verification import verify
from esc.pipeline import run
from esc.config import REFERENCE_DIR
import pandas as pd


def test_recorded_metrics():
    assert verify()["correct"] == 1823


def test_report_rebuild(tmp_path):
    output = run(recorded=True, output_dir=tmp_path / "run")
    for name in ("classwise_accuracy", "topk_accuracy", "audioset_all50_correlation_summary"):
        actual = pd.read_csv(output / "tables" / f"{name}.csv")
        expected = pd.read_csv(REFERENCE_DIR / f"{name}.csv")
        if "true_class" in actual.columns:
            actual = actual.sort_values("true_class").reset_index(drop=True)
            expected = expected.sort_values("true_class").reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-12, rtol=0)
    assert len(list((output / "figures").glob("*.png"))) == 7

    assert {p.stem for p in (output / "charts").glob("*.png")} == {
        "prompt_performance", "topk_performance", "classwise_performance",
        "confusion_matrix", "similarity_margin", "audioset_correlations"
    }

    assert pd.read_csv(output / "tables/family_accuracy.csv").samples.sum() == 2000
    assert pd.read_csv(output / "tables/error_pairs.csv").clips.sum() == 177
    assert pd.read_csv(output / "tables/rank_distribution.csv").clips.sum() == 2000
    assert len(pd.read_csv(output / "tables/class_metrics.csv")) == 50
