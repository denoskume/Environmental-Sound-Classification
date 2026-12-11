"""Read and validate the ESC-50 acquisition index."""
from pathlib import Path
import pandas as pd


def load_dataset(folder: Path):
    meta = pd.read_csv(folder / "meta/esc50.csv")
    required = {"filename", "category", "fold", "target"}
    if not required <= set(meta.columns):
        raise ValueError("Missing ESC-50 metadata fields")
    if meta[list(required)].isna().any().any() or meta.filename.duplicated().any():
        raise ValueError("Invalid or duplicate metadata")
    counts = meta.groupby("category").size()
    if len(meta) != 2000 or len(counts) != 50 or not counts.eq(40).all():
        raise ValueError("Expected 2,000 files, 50 classes and 40 samples per class")
    audio = folder / "audio"
    missing = [f for f in meta.filename if Path(f).name != f or not (audio / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing/invalid audio: {missing[:5]}")
    return meta, sorted(meta.category.unique()), audio
