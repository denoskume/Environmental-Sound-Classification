"""Evaluate the ten prompt strategies using the same model and sample order."""
import pandas as pd
from esc.classification.prompts import PROMPT_TEMPLATES
from esc.classification.inference import evaluate_template


def benchmark(model, meta, classes, device, audio_dir, top_k=10):
    records, predictions = [], {}
    for strategy, template in PROMPT_TEMPLATES.items():
        result = evaluate_template(model, meta, classes, template, strategy, device, audio_dir, top_k)
        predictions[strategy] = result.pop("predictions")
        records.append(result)
    results = pd.DataFrame(records).sort_values("top1_accuracy", ascending=False).reset_index(drop=True)
    results.insert(0, "rank", range(1, len(results) + 1))
    results["top1_accuracy_percent"] = results.top1_accuracy * 100
    return results, predictions
