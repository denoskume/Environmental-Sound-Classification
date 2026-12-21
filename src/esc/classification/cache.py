"""Run-scoped audio embedding reuse.

Problem
-------
Ten prompt strategies share the same audio recordings, so repeated audio
encoding adds unnecessary computation.

Approach
--------
Build an in-memory mapping from filename to normalized embedding within one
model execution.

Workflow
--------
Validate unique filenames, encode each clip once, return the cache and elapsed
time. The cache is never shared across runs.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd
    import torch
    from torch import Tensor
    from laion_clap import CLAP_Module

from time import perf_counter

from tqdm import tqdm

from esc.classification.embeddings import get_audio_embedding


def build_audio_cache(model: CLAP_Module, meta: pd.DataFrame, device: torch.device, audio_dir: Path) -> tuple[dict[str, Tensor], float]:
    """Encode each recording once for all prompt strategies.

    Parameters
    ----------
    model : CLAP_Module
        Pretrained model shared by the current benchmark.
    meta : DataFrame
        Audio inventory with unique filenames.
    device : torch.device
        Embedding device.
    audio_dir : Path
        Directory containing the WAV recordings.

    Returns
    -------
    cache : dict
        Filename-to-embedding mapping.
    elapsed : float
        Cache construction time in seconds.
    """
    if meta.empty or not meta.filename.is_unique:
        raise ValueError("Cache requires unique, nonempty audio filenames")
    # Measure audio encoding separately from prompt matching.
    start = perf_counter()
    cache = {
        filename: get_audio_embedding(model, audio_dir / filename, device)
        for filename in tqdm(meta.filename, desc="Audio embeddings")
    }
    return cache, perf_counter() - start
