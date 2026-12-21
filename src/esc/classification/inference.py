"""Zero-shot classification using audio-text similarity.

Problem
-------
Assign an environmental sound label without training a task-specific
classifier.

Approach
--------
Compare normalized audio and text embeddings by cosine similarity, then retain
the ten highest-scoring classes.

Workflow
--------
Encode a prompt set, load or reuse each audio embedding, rank similarities and
record predictions, scores, margins and timing.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from torch import Tensor
    from laion_clap import CLAP_Module

import time
import pandas as pd
from esc.classification.embeddings import get_text_embeddings, get_audio_embedding


def rank_embeddings(audio: Tensor, text: Tensor, top_k: int = 10) -> tuple[Tensor, Tensor]:
    """Return descending cosine scores and their class indices for one audio embedding.

    Parameters
    ----------
    audio : Tensor
        Unit-length audio embedding of shape (1, D).
    text : Tensor
        Normalized text embeddings of shape (classes, D) in label order.
    top_k : int, optional
        Number of scores to retain, at most the number of candidate labels.

    Returns
    -------
    tuple
        Descending cosine similarities and zero-based text row indices, each of
        length top_k.
    """
    import torch

    return torch.topk((audio @ text.T).squeeze(0), k=top_k)


def evaluate_template(model: CLAP_Module, meta: pd.DataFrame, classes: list[str],
                      template: str, strategy_name: str, device: torch.device,
                      audio_dir: Path, top_k: int = 10,
                      audio_cache: dict[str, Tensor] | None = None) -> dict:
    """Evaluate one prompt strategy on the supplied audio inventory.

    Parameters
    ----------
    model : CLAP_Module
        Pretrained audio-text model.
    meta : DataFrame
        Ordered filenames and ground-truth categories.
    classes : list of str
        Labels aligned with the text embeddings.
    template : str
        Text prompt pattern for each label.
    strategy_name : str
        Identifier used in the benchmark.
    device : torch.device
        Device used for inference.
    audio_dir : Path
        Directory containing WAV files.
    top_k : int, optional
        Number of ranked classes; at least two are required for the margin.
    audio_cache : dict, optional
        Run-local normalized embeddings keyed by filename.

    Returns
    -------
    dict
        Strategy identifier, template, Top-1 accuracy, timing and per-clip
        ranked predictions with cosine scores.

    Raises
    ------
    ValueError
        The ranking requests fewer than two or more than the available classes.

    Notes
    -----
    The Top-1 minus Top-2 similarity margin is not a calibrated probability.
    """

    from tqdm import tqdm

    if not 2 <= top_k <= len(classes):
        raise ValueError('top_k must be between 2 and the number of classes')
    _, text_embed = get_text_embeddings(model, classes, template, device)

    records = []
    start_time = time.time()
    top_k = min(top_k, len(classes))

    for _, row in tqdm(meta.iterrows(), total=len(meta), desc=strategy_name):
        audio_path = audio_dir / row["filename"]
        true_class = row["category"]

        audio_embed = (get_audio_embedding(model, audio_path, device)
                       if audio_cache is None else audio_cache[row['filename']])
        # Unit-length vectors turn the dot product into cosine similarity.
        top_values, top_indices = rank_embeddings(audio_embed, text_embed, top_k)
        top_classes = [classes[idx.item()] for idx in top_indices]

        pred_class = top_classes[0]

        # Store ground truth separately from ranked predictions for later evaluation.
        record = {
            "filename": row["filename"],
            "true_class": true_class,
            "predicted_class": pred_class,
            "correct": pred_class == true_class,
            "top1_similarity": top_values[0].item(),
            "top2_similarity": top_values[1].item(),
            "margin": top_values[0].item() - top_values[1].item(),
        }

        for rank in range(top_k):
            record[f"top{rank + 1}_class"] = top_classes[rank]
            record[f"top{rank + 1}_similarity"] = top_values[rank].item()

        records.append(record)

    elapsed = time.time() - start_time
    predictions_df = pd.DataFrame(records)
    accuracy = predictions_df["correct"].mean()

    return {
        "strategy": strategy_name,
        "template": template,
        "top1_accuracy": accuracy,
        "total_runtime_seconds": elapsed,
        "runtime_per_audio_seconds": elapsed / len(meta),
        "predictions": predictions_df,
    }
