"""Check that audio encoding is shared safely across prompt strategies."""
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import pytest
from esc.classification.cache import build_audio_cache
from esc.evaluation.benchmark import benchmark


def test_cache_builds_once_per_file():
    """Require a single encoder call for each distinct recording."""
    meta = pd.DataFrame({"filename": ["a.wav", "b.wav"]})
    with patch("esc.classification.cache.get_audio_embedding", side_effect=[object(), object()]) as encode:
        cache, elapsed = build_audio_cache(None, meta, "cpu", Path("."))
    assert list(cache) == ["a.wav", "b.wav"]
    assert encode.call_count == 2
    assert elapsed >= 0


def test_duplicate_filenames_rejected():
    """Prevent repeated filenames from silently replacing cache entries."""
    with pytest.raises(ValueError):
        build_audio_cache(None, pd.DataFrame({"filename": ["a.wav", "a.wav"]}), "cpu", Path("."))


def test_cache_shared_across_ten_strategies():
    """Check that all templates reuse the same recording embeddings."""
    meta = pd.DataFrame({"filename": ["a.wav", "b.wav"]})
    cache = {"a.wav": object(), "b.wav": object()}
    timing = {}
    with patch("esc.evaluation.benchmark.build_audio_cache", return_value=(cache, 1.0)) as build:
        with patch("esc.evaluation.benchmark.evaluate_template", side_effect=lambda *a, **k: {
            "strategy": a[4], "template": a[3], "top1_accuracy": .5, "predictions": pd.DataFrame()
        }) as evaluate:
            results, predictions = benchmark(None, meta, ["a", "b"], "cpu", Path("."), cached=True, timing=timing)
    assert build.call_count == 1
    assert evaluate.call_count == 10
    assert all(call.kwargs["audio_cache"] is cache for call in evaluate.call_args_list)
    assert len(results) == len(predictions) == 10
    assert timing["audio_encodings"] == 2
