"""Load CLAP and record the precise checkpoint used for each new run."""
from hashlib import sha256
from pathlib import Path
from importlib.metadata import version

CHECKPOINT_NAME = "630k-audioset-best.pt"
CHECKPOINT_REPO = "lukewys/laion_clap"
CHECKPOINT_SHA256 = "8053c9775516af2f4902e1e8281e356cc1bf7a85e8b761908170767b77c3f037"


def file_sha256(path):
    with open(path, "rb") as stream:
        return sha256_file(stream)


def sha256_file(stream):
    digest = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def resolve_checkpoint(checkpoint=None):
    if checkpoint is None:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=CHECKPOINT_REPO, filename=CHECKPOINT_NAME))
        if file_sha256(path) != CHECKPOINT_SHA256:
            raise ValueError("Published CLAP checkpoint digest mismatch")
        return path
    return Path(checkpoint).resolve(strict=True)


def load_model(checkpoint=None):
    import laion_clap
    import torch

    checkpoint = resolve_checkpoint(checkpoint)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = laion_clap.CLAP_Module(enable_fusion=False)
    model.load_ckpt(ckpt=str(checkpoint))
    model = model.to(device)
    model.eval()
    return model, device


def provenance(checkpoint, device):
    return {
        "checkpoint": Path(checkpoint).name,
        "checkpoint_sha256": file_sha256(checkpoint),
        "device": str(device),
        "versions": {name: version(name) for name in (
            "laion-clap", "torch", "torchaudio", "torchvision", "transformers",
            "numpy", "pandas", "scipy", "librosa"
        )},
    }
