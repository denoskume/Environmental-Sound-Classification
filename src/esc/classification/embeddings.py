"""Audio and text embeddings for zero-shot recognition.

Need: audio recordings and natural-language labels must share a comparable representation.
Approach: use the pretrained CLAP encoders and normalize each embedding with its L2 norm.
Workflow: format the class prompts, encode text and WAV files, then return unit-length vectors. No parameters are trained.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from torch import Tensor
    from laion_clap import CLAP_Module

def clean_class_name(class_name: str) -> str:
    """Convert an ESC-50 identifier to natural text without changing its meaning."""
    return class_name.replace("_", " ")


def normalize(x: Tensor) -> Tensor:
    """Normalize embeddings along the last dimension so their dot product equals cosine similarity."""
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
