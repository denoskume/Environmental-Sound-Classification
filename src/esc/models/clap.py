"""Pretrained CLAP model loading and provenance.

Problem
-------
Every inference run must identify its model checkpoint and software
environment.

Approach
--------
Verify the published non-fusion checkpoint by SHA-256, permit explicit local
checkpoints and select CPU or CUDA at runtime.

Workflow
--------
Resolve the checkpoint, initialize CLAP, load weights, switch to evaluation
mode and collect version and digest metadata.
"""
from __future__ import annotations

from typing import BinaryIO, TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from laion_clap import CLAP_Module

from hashlib import sha256
from pathlib import Path
from importlib.metadata import version

CHECKPOINT_NAME = "630k-audioset-best.pt"
CHECKPOINT_REPO = "lukewys/laion_clap"
CHECKPOINT_SHA256 = "8053c9775516af2f4902e1e8281e356cc1bf7a85e8b761908170767b77c3f037"


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading all its bytes into memory.

    Parameters
    ----------
    path : Path
        Readable file whose exact bytes identify the model artifact.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest of the file contents.
    """
    with open(path, "rb") as stream:
        return sha256_file(stream)


def sha256_file(stream: BinaryIO) -> str:
    """Hash a binary stream in one-megabyte blocks.

    Parameters
    ----------
    stream : BinaryIO
        Binary stream read from its current position through end of file.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest of the bytes consumed.
    """
    digest = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def resolve_checkpoint(checkpoint: Path | None = None) -> Path:
    """Locate a supplied checkpoint or download and verify the published default.

    Parameters
    ----------
    checkpoint : Path, optional
        Explicit weights path. Omit to use the published checkpoint.

    Returns
    -------
    Path
        Resolved path to the model weights.

    Raises
    ------
    ValueError
        The published checkpoint digest does not match.
    """
    if checkpoint is None:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=CHECKPOINT_REPO, filename=CHECKPOINT_NAME))
        if file_sha256(path) != CHECKPOINT_SHA256:
            raise ValueError("Published CLAP checkpoint digest mismatch")
        return path
    return Path(checkpoint).resolve(strict=True)


def load_model(checkpoint: Path | None = None) -> tuple[CLAP_Module, torch.device]:
    """Initialize the pretrained CLAP model for inference.

    Parameters
    ----------
    checkpoint : Path, optional
        Local weight file; use the verified default if omitted.

    Returns
    -------
    model : CLAP_Module
        Model with fusion disabled and evaluation mode enabled.
    device : torch.device
        CUDA when available, otherwise CPU.
    """
    import laion_clap
    import torch

    checkpoint = resolve_checkpoint(checkpoint)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        model = laion_clap.CLAP_Module(enable_fusion=False, device=str(device))
    except RuntimeError as error:
        # LAION-CLAP hides HTSAT construction errors behind a generic RuntimeError.
        cause = error.__context__ or error.__cause__
        if cause is not None and "Import Model for" in str(error):
            raise RuntimeError(f"CLAP audio encoder initialization failed: {type(cause).__name__}: {cause}") from error
        raise
    model.load_ckpt(ckpt=str(checkpoint))
    model = model.to(device)
    model.eval()
    return model, device


def provenance(checkpoint: Path, device: torch.device) -> dict:
    """Record the checkpoint filename, SHA-256 digest, execution device and dependency versions.

    Parameters
    ----------
    checkpoint : Path
        Local model weights used during inference.
    device : torch.device
        Device on which CLAP runs.

    Returns
    -------
    dict
        Model identity and execution metadata for the run record.
    """
    return {
        "checkpoint": Path(checkpoint).name,
        "checkpoint_sha256": file_sha256(checkpoint),
        "device": str(device),
        "versions": {name: version(name) for name in (
            "laion-clap", "torch", "torchaudio", "torchvision", "transformers",
            "numpy", "pandas", "scipy", "librosa"
        )},
    }
