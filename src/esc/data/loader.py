"""ESC-50 inventory validation.

Problem
-------
All strategies must evaluate the same labeled recordings in the same order.

Approach
--------
Verify required metadata, unique filenames, balanced class counts and the
existence of each audio file.

Workflow
--------
Read the index, validate 2,000 clips and 50 classes, return the metadata,
sorted labels and audio directory.
"""
from pathlib import Path
import pandas as pd


def load_dataset(folder: Path) -> tuple[pd.DataFrame, list[str], Path]:
    """Load and validate the ESC-50 inventory.

    Parameters
    ----------
    folder : Path
        Dataset root containing meta/esc50.csv and audio/.

    Returns
    -------
    meta : DataFrame
        Clip records in metadata order.
    classes : list of str
        Sorted sound identifiers for the text encoder.
    audio : Path
        Directory containing the corresponding recordings.

    Raises
    ------
    ValueError
        If metadata is incomplete, duplicated or unbalanced.
    FileNotFoundError
        If an audio file is missing or its filename is invalid.
    """
    meta = pd.read_csv(folder / "meta/esc50.csv")
    required = {"filename", "category", "fold", "target"}
    if not required <= set(meta.columns):
        raise ValueError("Missing ESC-50 metadata fields")
    if meta[list(required)].isna().any().any() or meta.filename.duplicated().any():
        raise ValueError("Invalid or duplicate metadata")
    # Class balance makes the overall accuracy equal to mean class recall.
    counts = meta.groupby("category").size()
    if len(meta) != 2000 or len(counts) != 50 or not counts.eq(40).all():
        raise ValueError("Expected 2,000 files, 50 classes and 40 samples per class")
    audio = folder / "audio"
    missing = [f for f in meta.filename if Path(f).name != f or not (audio / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing/invalid audio: {missing[:5]}")
    return meta, sorted(meta.category.unique()), audio
