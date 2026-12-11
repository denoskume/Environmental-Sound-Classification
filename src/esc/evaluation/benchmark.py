"""Evaluate the ten prompt strategies using the same model and sample order."""
from time import perf_counter

import pandas as pd
from esc.classification.cache import build_audio_cache
from esc.classification.prompts import PROMPT_TEMPLATES
from esc.classification.inference import evaluate_template


def benchmark(model, meta, classes, device, audio_dir, top_k=10, *, cached=False, timing=None):
    start = perf_counter()
    cache, encoding_seconds = (build_audio_cache(model, meta, device, audio_dir)
                               if cached else (None, None))
    records, predictions = [], {}
    for strategy, template in PROMPT_TEMPLATES.items():
        result = evaluate_template(model, meta, classes, template, strategy, device, audio_dir, top_k, audio_cache=cache)
        predictions[strategy] = result.pop("predictions")
        records.append(result)
    results = pd.DataFrame(records).sort_values("top1_accuracy", ascending=False).reset_index(drop=True)
    results.insert(0, "rank", range(1, len(results) + 1))
    results["top1_accuracy_percent"] = results.top1_accuracy * 100
    if timing is not None:
        timing.update({
            'cached': cached,
            'audio_encodings': len(meta) if cached else len(meta) * len(PROMPT_TEMPLATES),
            'audio_encoding_seconds': encoding_seconds,
            'benchmark_seconds': perf_counter() - start,
            'prompt_runtime_scope': 'matching with cached audio' if cached else 'audio encoding and matching',
        })
    return results, predictions
