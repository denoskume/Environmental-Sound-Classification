"""Classification performance and ranked recognition.

Problem
-------
Evaluate both the predicted label and whether the correct class occurs among
the alternatives.

Approach
--------
Compute per-class recall from labeled predictions, then evaluate cumulative
Top-k accuracy and the gain over the class-only baseline.

Workflow
--------
Aggregate correct decisions, compare ranked labels, summarize the best
strategy.
"""
import pandas as pd
from esc.classification.prompts import STRATEGY_DISPLAY_NAMES


def classwise_accuracy(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return sample counts, correct counts and recall per true class, with accuracy in fractions and percent.

    Parameters
    ----------
    predictions : DataFrame
        True class and Boolean correct flag for each recording.

    Returns
    -------
    DataFrame
        Counts and recall in fractions and percent, lowest recall first.
    """
    result = predictions.groupby("true_class").agg(
        samples=("correct", "size"), correct=("correct", "sum"),
        accuracy=("correct", "mean")
    ).reset_index()
    result["accuracy_percent"] = result["accuracy"] * 100
    return result.sort_values(["accuracy_percent", "true_class"], ascending=True).reset_index(drop=True)


def topk_accuracy(predictions: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    """Calculate cumulative recognition accuracy.

    Parameters
    ----------
    predictions : DataFrame
        True labels and ordered top1_class through topN_class columns.
    top_k : int, optional
        Maximum rank to evaluate.

    Returns
    -------
    DataFrame
        One row per k with accuracy as a fraction and a percentage.
    """
    rows = []
    for k in range(1, top_k + 1):
        cols = [f"top{i}_class" for i in range(1, k + 1)]
        # A clip is counted once if its true class occurs anywhere in the first k ranks.
        correct = predictions[cols].eq(predictions["true_class"], axis=0).any(axis=1)
        rows.append({"Top-k": f"Top-{k}", "Accuracy": correct.mean(),
                     "Accuracy (%)": correct.mean() * 100})
    return pd.DataFrame(rows)


def summary(results: pd.DataFrame, topk: pd.DataFrame) -> pd.DataFrame:
    """Summarize the best prompt, baseline gain in percentage points and selected Top-k metrics.

    Parameters
    ----------
    results : DataFrame
        Strategies sorted by descending Top-1 fraction, including class_only.
    topk : DataFrame
        Cumulative percentage accuracy including Top-2, Top-5 and Top-10.

    Returns
    -------
    DataFrame
        Best prompt, class-only gain in percentage points and cumulative
        accuracy.
    """
    best = results.iloc[0]
    baseline = results.loc[results.strategy == "class_only", "top1_accuracy"].iloc[0]
    lookup = dict(zip(topk["Top-k"], topk["Accuracy (%)"]))
    return pd.DataFrame([
        ("Best prompt strategy", STRATEGY_DISPLAY_NAMES[best.strategy]),
        ("Best prompt template", best.template),
        ("Best Top-1 accuracy (%)", best.top1_accuracy * 100),
        ("Class-only baseline (%)", baseline * 100),
        ("Improvement (percentage points)", (best.top1_accuracy - baseline) * 100),
        ("Top-2 accuracy (%)", lookup["Top-2"]),
        ("Top-5 accuracy (%)", lookup["Top-5"]),
        ("Top-10 accuracy (%)", lookup["Top-10"]),
    ], columns=["Metric", "Value"])
