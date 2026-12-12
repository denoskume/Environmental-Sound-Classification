"""Recompute evaluation metrics from saved ranked predictions."""
import pandas as pd
from esc.classification.prompts import STRATEGY_DISPLAY_NAMES


def classwise_accuracy(predictions):
    result = predictions.groupby("true_class").agg(
        samples=("correct", "size"), correct=("correct", "sum"),
        accuracy=("correct", "mean")
    ).reset_index()
    result["accuracy_percent"] = result["accuracy"] * 100
    return result.sort_values("accuracy_percent", ascending=True).reset_index(drop=True)


def topk_accuracy(predictions, top_k=10):
    rows = []
    for k in range(1, top_k + 1):
        cols = [f"top{i}_class" for i in range(1, k + 1)]
        correct = predictions[cols].eq(predictions["true_class"], axis=0).any(axis=1)
        rows.append({"Top-k": f"Top-{k}", "Accuracy": correct.mean(),
                     "Accuracy (%)": correct.mean() * 100})
    return pd.DataFrame(rows)


def summary(results, topk):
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
