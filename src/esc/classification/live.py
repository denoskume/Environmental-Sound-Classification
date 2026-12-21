"""On-demand sound recognition with the pretrained audio-text model.

Problem
-------
Classify new recordings rather than replay saved predictions.

Approach
--------
Reuse the existing normalized embedding functions and cosine ranking.

Workflow
--------
Validate WAV inputs, encode each clip once, compare selected prompts, and
return ranked labels and measured inference times.
"""
from __future__ import annotations

from typing import TYPE_CHECKING
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from collections.abc import Callable, Mapping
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
MAX_SECONDS = 10
MAX_CLIPS = 20
MAX_CLASSES = 50
MAX_CUSTOM_PROMPTS = 5


def validate_audio(payload: bytes) -> float:
    """Check WAV size, sampling rate, channels and duration before encoding.

    Parameters
    ----------
    payload : bytes
        Complete mono or stereo WAV file, at most 8 MiB.

    Returns
    -------
    float
        Clip duration in seconds.

    Raises
    ------
    ValueError
        The WAV violates the size, duration (0.1 to 10 seconds), sample rate (8
        to 96 kHz), channel or finite sample requirements.
    """
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError("WAV must be between 1 byte and 8 MiB.")
    rate, samples = wavfile.read(BytesIO(payload))
    if not 8000 <= rate <= 96000 or samples.ndim not in (1, 2):
        raise ValueError("Unsupported WAV sampling rate or shape.")
    if samples.ndim == 2 and samples.shape[1] not in (1, 2):
        raise ValueError("Use mono or stereo WAV.")
    duration = len(samples) / rate
    if not 0.1 <= duration <= MAX_SECONDS or not np.isfinite(samples).all():
        raise ValueError("WAV must contain finite samples and last 0.1–10 seconds.")
    return duration


def parse_classes(text: str) -> list[str]:
    r"""Parse 2–50 distinct candidate labels, one per line.

    Parameters
    ----------
    text : str
        One candidate per line. Blank lines are ignored.

    Returns
    -------
    list
        Trimmed labels in input order, preserving spelling and underscores.

    Raises
    ------
    ValueError
        The count is outside 2 to 50, a label exceeds 80 characters or
        normalized labels collide.

    Examples
    --------
    >>> parse_classes("dog\nrain")
    ['dog', 'rain']
    """
    labels = [line.strip() for line in text.splitlines() if line.strip()]
    normalized = [label.replace("_", " ").casefold() for label in labels]
    if not 2 <= len(labels) <= MAX_CLASSES or len(set(normalized)) != len(labels):
        raise ValueError("Provide 2–50 distinct candidate classes.")
    if any(len(label) > 80 for label in labels):
        raise ValueError("Each class label must contain at most 80 characters.")
    return labels


def parse_templates(text: str) -> dict[str, str]:
    """Parse up to five custom templates with exactly one class placeholder.

    Parameters
    ----------
    text : str
        One template per line with a single {} insertion point for the label.

    Returns
    -------
    dict
        Templates keyed by custom_1, custom_2 and so on in input order.

    Raises
    ------
    ValueError
        Templates repeat, exceed five entries or 180 characters each, or contain
        invalid braces.
    """
    templates = [line.strip() for line in text.splitlines() if line.strip()]
    if len(templates) > MAX_CUSTOM_PROMPTS or len(set(templates)) != len(templates):
        raise ValueError("Provide at most five distinct custom prompts.")
    for template in templates:
        remainder = template.replace("{}", "")
        if len(template) > 180 or template.count("{}") != 1 or "{" in remainder or "}" in remainder:
            raise ValueError("Each custom prompt must contain exactly one {} placeholder and at most 180 characters.")
    return {f"custom_{i}": template for i, template in enumerate(templates, 1)}


def classify_audio(model: CLAP_Module, device: torch.device, clips: list[tuple[str, bytes]], classes: list[str],
                   strategies: list[str], progress: Callable | None = None, *,
                   templates: Mapping[str, str] | None = None, top_k: int = 10) -> pd.DataFrame:
    """Generate fresh ranked predictions for each clip and prompt.

    Parameters
    ----------
    model : CLAP_Module
        Pretrained encoder shared across recordings.
    device : torch.device
        Device for audio and text inference.
    clips : list
        Pairs of display filenames and WAV bytes.
    classes : list
        Ordered candidate class identifiers.
    strategies : list
        Keys from the selected prompt catalogue.
    progress : callable, optional
        Receives completed clip count and total count.
    templates : mapping, optional
        Validated prompt templates; defaults to the ten research strategies.
    top_k : int, optional
        Maximum number of returned classes, capped at the candidate count.

    Returns
    -------
    DataFrame
        One row per clip, strategy and rank. Similarities are not probabilities.

    Raises
    ------
    ValueError
        Clip count, strategy selection, candidate labels or ranking depth are
        invalid.
    """
    if not 1 <= len(clips) <= MAX_CLIPS:
        raise ValueError("Select between 1 and 20 recordings.")
    catalogue = PROMPT_TEMPLATES if templates is None else dict(templates)
    if not strategies or len(strategies) > 15 or len(set(strategies)) != len(strategies) or not set(strategies) <= catalogue.keys():
        raise ValueError("Select valid, unique prompt strategies.")
    if parse_classes("\n".join(classes)) != classes or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("Invalid candidate classes or rank limit.")
    for key in strategies:
        parse_templates(catalogue[key])
    rank_limit = min(top_k, len(classes))
    for _, payload in clips:
        validate_audio(payload)

    # Text embeddings are shared by all clips in this execution.
    text = {key: get_text_embeddings(model, classes, catalogue[key], device)[1]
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
                values, indices = rank_embeddings(audio, text[key], rank_limit)
                elapsed = perf_counter() - start
                for rank, (value, label) in enumerate(zip(values.tolist(), indices.tolist()), 1):
                    rows.append({"clip_id": index, "filename": name, "strategy": key,
                                 "rank": rank, "template": catalogue[key], "predicted_class": classes[label],
                                 "similarity": value, "audio_encoding_seconds": encoding,
                                 "matching_seconds": elapsed})
            if progress:
                progress(index + 1, len(clips))
    return pd.DataFrame(rows)
