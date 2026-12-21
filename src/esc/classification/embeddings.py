"""Audio and text embeddings for zero-shot recognition.

Problem
-------
Audio recordings and natural-language labels must share a comparable
representation.

Approach
--------
Use the pretrained CLAP encoders and normalize each embedding with its L2
norm.

Workflow
--------
Format the class prompts, encode text and WAV files, then return unit-length
vectors. No parameters are trained.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from torch import Tensor
    from laion_clap import CLAP_Module

def clean_class_name(class_name: str) -> str:
    """Convert an ESC-50 identifier to natural text without changing its meaning.

    Parameters
    ----------
    class_name : str
        ESC-50 category identifier, possibly containing underscores.

    Returns
    -------
    str
        Label with underscores replaced by spaces for insertion into prompts.

    Examples
    --------
    >>> clean_class_name("door_wood_knock")
    'door wood knock'
    """
    return class_name.replace("_", " ")


def normalize(x: Tensor) -> Tensor:
    """Normalize embeddings along the last dimension so their dot product equals cosine similarity.

    Parameters
    ----------
    x : Tensor
        Nonzero embedding vectors along the last dimension.

    Returns
    -------
    Tensor
        Same shape as the input, with unit L2 norm along the final axis.
    """
    return x / x.norm(dim=-1, keepdim=True)


def get_text_embeddings(model: CLAP_Module, classes: list[str], template: str, device: torch.device) -> tuple[list[str], Tensor]:
    """Generate text embeddings for one prompt strategy.

    Parameters
    ----------
    model : CLAP_Module
        Pretrained model in evaluation mode.
    classes : list of str
        Ordered ESC-50 identifiers.
    template : str
        Text template containing the class placeholder.
    device : torch.device
        Device used for similarity calculations.

    Returns
    -------
    prompts : list of str
        Formatted text in class order.
    text_embed : Tensor
        L2-normalized embeddings, one row per class.
    """
    # Preserve class order so each similarity index identifies the correct label.
    prompts = [template.format(clean_class_name(c)) for c in classes]

    import torch

    # Inference does not update the pretrained encoders.
    with torch.no_grad():
        text_embed = model.get_text_embedding(prompts, use_tensor=True)

    text_embed = normalize(text_embed.to(device))
    return prompts, text_embed


def get_audio_embedding(model: CLAP_Module, audio_path: Path, device: torch.device) -> Tensor:
    """Encode one WAV recording without gradient tracking.

    Parameters
    ----------
    model : CLAP_Module
        Pretrained audio-text model.
    audio_path : Path
        Recording to encode.
    device : torch.device
        Device used for similarity calculations.

    Returns
    -------
    Tensor
        Unit-length audio embedding with one batch row.
    """
    import torch

    with torch.no_grad():
        audio_embed = model.get_audio_embedding_from_filelist(
            x=[str(audio_path)],
            use_tensor=True
        )

    audio_embed = normalize(audio_embed.to(device))
    return audio_embed
