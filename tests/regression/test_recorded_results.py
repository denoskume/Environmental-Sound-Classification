"""Reproduce published evaluation tables from recorded predictions."""
from esc.evaluation.verification import verify
from esc.pipeline import run
from esc.config import REFERENCE_DIR
import pandas as pd


def test_recorded_metrics():
    """Recalculate the published metrics from the saved predictions."""
    assert verify()["correct"] == 1823


def test_report_rebuild(tmp_path):
    """Rebuild the report in temporary storage and compare the exported tables."""
    output = run(recorded=True, output_dir=tmp_path / "run")
    for name in ("classwise_accuracy", "topk_accuracy", "audioset_all50_correlation_summary",
                 "prompt_accuracy_results", "predictions_best_prompt", "esc50_metadata_preview",
                 "esc50_class_list", "prompt_strategy_comparison_table",
                 "classwise_lowest_highest_accuracy", "audioset_all50_metadata_vs_esc50_accuracy"):
        actual = pd.read_csv(output / "tables" / f"{name}.csv")
        expected = pd.read_csv(REFERENCE_DIR / f"{name}.csv")
        if "true_class" in actual.columns:
            actual = actual.sort_values("true_class").reset_index(drop=True)
            expected = expected.sort_values("true_class").reset_index(drop=True)
        if name == "classwise_lowest_highest_accuracy":
            # The boundary can contain tied scores. Validate every selected
            # class against the full table and compare the ranked score profiles.
            all_classes = pd.read_csv(REFERENCE_DIR / "classwise_accuracy.csv")
            lookup = dict(zip(all_classes.true_class.str.replace("_", " ").str.title(),
                              all_classes.accuracy_percent))
            for group, ascending in [("Lowest-performing", True), ("Highest-performing", False)]:
                subset = actual[actual.Group.eq(group)]
                historical = expected[expected.Group.eq(group)]
                assert len(subset) == 10 and subset.Class.is_unique
                assert subset.Class.tolist() == subset.sort_values(
                    ["Accuracy (%)", "Class"], ascending=[ascending, True]).Class.tolist()
                assert all(abs(lookup[label] - value) < 1e-10
                           for label, value in zip(subset.Class, subset["Accuracy (%)"]))
                pd.testing.assert_series_equal(subset["Accuracy (%)"].reset_index(drop=True),
                                               historical["Accuracy (%)"].reset_index(drop=True),
                                               check_exact=False, atol=1e-12, rtol=0)
            continue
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

    summary = pd.read_csv(output / "tables/results_summary.csv").set_index("Metric").Value
    assert summary["Best prompt strategy"] == "Audio Recording"
    assert abs(float(summary["Best Top-1 accuracy (%)"]) - 91.15) < 1e-10
    assert abs(float(summary["Improvement (percentage points)"]) - 8.10) < 1e-10
    assert abs(float(summary["Top-10 accuracy (%)"]) - 99.55) < 1e-10
    assert (output / "run.json").is_file()
