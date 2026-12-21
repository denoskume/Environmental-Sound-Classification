"""Project the ESC-50 recordings onto two principal components.

Usage
-----
    python scripts/build_audio_pca.py --output pca-review

Inputs
------
Use --dataset for an existing ESC-50 root or allow the loader to download
it. The model checkpoint and reference inventory are required.

Workflow
--------
Sort by filename, verify the label and fold inventory, encode each clip once
and project the normalized embeddings. Seeds are fixed for the recorded
setup. PCA provides a descriptive view of the embedding space.

Outputs
-------
Save esc50_audio_pca.csv, embeddings.npz and audio_pca.json under --output.
Assert balanced class counts and finite centered coordinates.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd

from esc.config import DATA_DIR, REFERENCE_DIR
from esc.data.download import download_dataset
from esc.data.loader import load_dataset
from esc.classification.cache import build_audio_cache
from esc.evaluation.diagnostics import annotate
from esc.evaluation.projection import project_embeddings
from esc.models.clap import load_model, resolve_checkpoint, provenance, file_sha256


def main() -> None:
    """Validate the inventory and save projection coordinates with model
    provenance.
    """
    parser = ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None,
        epilog="Example: python scripts/build_audio_pca.py --output pca-review",
    )
    parser.add_argument("--dataset", type=Path, help="Local ESC-50 root. Omit to locate or download the dataset.")
    parser.add_argument("--output", type=Path, default=Path("pca-review"), help="Destination for coordinates, embeddings and metadata.")
    args = parser.parse_args()

    # Reading --help should not require the inference environment.
    import torch

    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    root = args.dataset or download_dataset(DATA_DIR)
    meta, _, audio = load_dataset(root)
    # Join projection rows to the same clip order used for the labels.
    meta = meta.sort_values("filename").reset_index(drop=True)
    reference = pd.read_csv(REFERENCE_DIR / "predictions_best_prompt.csv")
    annotated = annotate(reference)[["filename", "true_class", "family", "fold", "target"]]
    annotated = annotated.sort_values("filename").reset_index(drop=True)
    assert annotated.filename.equals(meta.filename)
    assert annotated.true_class.equals(meta.category)
    assert annotated.fold.equals(meta.fold)
    assert annotated.target.equals(meta.target)
    checkpoint = resolve_checkpoint()
    model, device = load_model(checkpoint)
    cache, seconds = build_audio_cache(model, meta, device, audio)
    embeddings = np.vstack([cache[name].detach().cpu().numpy().reshape(-1) for name in meta.filename])
    coordinates, ratio = project_embeddings(embeddings)
    projection = annotated.assign(pc1=coordinates[:, 0], pc2=coordinates[:, 1])
    assert len(projection) == 2000 and projection.filename.is_unique
    assert projection.groupby("family").size().eq(400).all()
    assert projection.groupby("true_class").size().eq(40).all()
    assert np.isfinite(coordinates).all()
    assert np.allclose(coordinates.mean(axis=0), 0, atol=1e-12)
    projection.to_csv(args.output / "esc50_audio_pca.csv", index=False, float_format="%.12g")
    np.savez_compressed(args.output / "embeddings.npz", filename=meta.filename.to_numpy(dtype=str),
                        embeddings=embeddings)
    report = provenance(checkpoint, device)
    report.update({"samples": len(projection), "embedding_dimension": embeddings.shape[1],
                   "families": projection.groupby("family").size().to_dict(),
                   "explained_variance_ratio": ratio.tolist(),
                   "encoding_seconds": seconds, "seed": 0, "method": "centered full SVD",
                   "metadata_sha256": file_sha256(root / "meta/esc50.csv"),
                   "embedding_archive_sha256": file_sha256(args.output / "embeddings.npz"),
                   "projection_sha256": file_sha256(args.output / "esc50_audio_pca.csv")})
    (args.output / "audio_pca.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
