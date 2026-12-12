"""On-demand sound recognition with the pretrained audio-text model.

Need: classify new recordings rather than replay saved predictions.
Approach: reuse the existing normalized embedding functions and cosine ranking.
Workflow: validate WAV inputs, encode each clip once, compare selected prompts,
and return ranked labels and measured inference times.
"""
from __future__ import annotations

from typing import TYPE_CHECKING
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from collections.abc import Callable
from io import BytesIO

import numpy as np
import pandas as pd
from scipy.io import wavfile

from esc.classification.embeddings import get_audio_embedding, get_text_embeddings
from esc.classification.prompts import PROMPT_TEMPLATES
from esc.classification.inference import rank_embeddings

if TYPE_CHECKING:
    import torch
    from laion_clap import CLAP_Module

MAX_BYTES = 8 * 1024 * 1024
MAX_SECONDS = 30
MAX_CLIPS = 20


def validate_audio(payload: bytes) -> float:
    """Check WAV size, sampling rate, channels and duration before encoding."""
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError("WAV must be between 1 byte and 8 MiB.")
    rate, samples = wavfile.read(BytesIO(payload))
    if not 8000 <= rate <= 96000 or samples.ndim not in (1, 2):
        raise ValueError("Unsupported WAV sampling rate or shape.")
    if samples.ndim == 2 and samples.shape[1] not in (1, 2):
        raise ValueError("Use mono or stereo WAV.")
    duration = len(samples) / rate
    if not 0.1 <= duration <= MAX_SECONDS or not np.isfinite(samples).all():
        raise ValueError("WAV must contain finite samples and last 0.1–30 seconds.")
    return duration


def classify_audio(model: CLAP_Module, device: torch.device, clips: list[tuple[str, bytes]], classes: list[str],
                   strategies: list[str], progress: Callable | None = None) -> pd.DataFrame:
    """Generate fresh Top-10 predictions for each clip and prompt.

    Parameters
    ----------
    clips : list
        Pairs of display filenames and WAV bytes.
    classes : list
        Ordered candidate class identifiers.
    strategies : list
        Keys from the fixed prompt catalogue.
    progress : callable, optional
        Receives completed clip count and total count.

    Returns
    -------
    DataFrame
        One row per clip, strategy and rank. Similarities are not probabilities.
    """
    if not 1 <= len(clips) <= MAX_CLIPS:
        raise ValueError("Select between 1 and 20 recordings.")
    if not strategies or len(set(strategies)) != len(strategies) or not set(strategies) <= PROMPT_TEMPLATES.keys():
        raise ValueError("Select valid, unique prompt strategies.")
    if len(classes) < 10 or len(set(classes)) != len(classes):
        raise ValueError("At least ten unique candidate classes are required.")
    for _, payload in clips:
        validate_audio(payload)

    # Text embeddings are shared by all clips in this execution.
    text = {key: get_text_embeddings(model, classes, PROMPT_TEMPLATES[key], device)[1]
            for key in strategies}
    rows = []
    with TemporaryDirectory(prefix="esc-live-") as directory:
        for index, (name, payload) in enumerate(clips):
            path = Path(directory) / "clip.wav"
            path.write_bytes(payload)
            start = perf_counter()
            audio = get_audio_embedding(model, path, device)
            encoding = perf_counter() - start
            for key in strategies:
                start = perf_counter()
                values, indices = rank_embeddings(audio, text[key])
                elapsed = perf_counter() - start
                for rank, (value, label) in enumerate(zip(values.tolist(), indices.tolist()), 1):
                    rows.append({"clip_id": index, "filename": name, "strategy": key,
                                 "rank": rank, "predicted_class": classes[label],
                                 "similarity": value, "audio_encoding_seconds": encoding,
                                 "matching_seconds": elapsed})
            if progress:
                progress(index + 1, len(clips))
    return pd.DataFrame(rows)
