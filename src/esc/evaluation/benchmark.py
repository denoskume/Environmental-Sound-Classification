"""Controlled comparison of prompt strategies.

Problem
-------
Isolate the effect of text wording while keeping the model and evaluated
recordings fixed.

Approach
--------
Run the ten templates against the same ordered inventory, with optional
run-local embedding reuse.

Workflow
--------
Prepare the cache when requested, evaluate each strategy, collect predictions
and timing, rank results by accuracy.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from laion_clap import CLAP_Module

from time import perf_counter

import pandas as pd
from esc.classification.cache import build_audio_cache
from esc.classification.prompts import PROMPT_TEMPLATES
from esc.classification.inference import evaluate_template


def benchmark(model: CLAP_Module, meta: pd.DataFrame, classes: list[str],
              device: torch.device, audio_dir: Path, top_k: int = 10, *,
              cached: bool = False, timing: dict | None = None) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate all prompt templates on a shared audio inventory.

    Purpose
    -------
    Measure how prompt wording affects recognition with a fixed encoder.

    Experimental Design
    -------------------
    Score every template on the same labeled clips. Rank strategies by Top-1
    accuracy. The winning score describes this inventory because selection and
    evaluation use the same examples.

    Parameters
    ----------
    model : CLAP_Module
        Pretrained model.
    meta : DataFrame
        Audio metadata in evaluation order.
    classes : list of str
        Ordered text labels.
    device : torch.device
        Model device.
    audio_dir : Path
        Recording directory.
    top_k : int, optional
        Number of ranked labels per clip.
    cached : bool, optional
        Reuse audio embeddings within this run.
    timing : dict, optional
        Dictionary updated with encoding counts and elapsed seconds.

    Returns
    -------
    results : DataFrame
        Ranked prompt accuracies and timings.
    predictions : dict of DataFrame
        Complete per-strategy prediction tables.
    """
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
    # Cached per-prompt timings exclude the shared audio encoding stage.
    if timing is not None:
        timing.update({
            'cached': cached,
            'audio_encodings': len(meta) if cached else len(meta) * len(PROMPT_TEMPLATES),
            'audio_encoding_seconds': encoding_seconds,
            'benchmark_seconds': perf_counter() - start,
            'prompt_runtime_scope': 'matching with cached audio' if cached else 'audio encoding and matching',
        })
    return results, predictions
