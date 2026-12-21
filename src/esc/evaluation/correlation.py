"""Exploratory AudioSet metadata correlations.

Problem
-------
Examine whether class-level recognition varies with reported annotation
quality or audio-event coverage.

Approach
--------
Join the curated label mapping, transform video counts logarithmically and
compute Pearson and Spearman correlations.

Workflow
--------
Normalize identifiers, verify complete coverage, calculate both coefficients
and p-values. The analysis does not measure exact CLAP training exposure.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def correlate(classwise: pd.DataFrame, metadata_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare ESC-50 accuracy with AudioSet metadata.

    Parameters
    ----------
    classwise : DataFrame
        Per-class accuracy in percent.
    metadata_path : Path
        CSV with mapped AudioSet labels, quality estimates and video counts.

    Returns
    -------
    merged : DataFrame
        Matched class metrics and logarithmic video coverage.
    correlations : DataFrame
        Pearson and Spearman coefficients and p-values for each variable.
    """
    metadata = pd.read_csv(metadata_path)
    merged = classwise.assign(esc50_key=classwise.true_class.str.strip().str.lower().str.replace(" ", "_").str.replace("-", "_")).merge(metadata, on="esc50_key", how="left", validate="one_to_one")
    if len(merged) != 50 or merged["AudioSet Label"].isna().any():
        raise ValueError("AudioSet mapping must cover all 50 ESC-50 classes")
    # Logarithmic coverage reduces the spread of video counts across classes.
    merged["log10_AudioSet_Videos"] = np.log10(merged["AudioSet Videos"])
    rows = []
    for label, column in [("AudioSet Quality (%)", "AudioSet Quality (%)"), ("log10(AudioSet Videos)", "log10_AudioSet_Videos")]:
        p, pp = pearsonr(merged["accuracy_percent"], merged[column])
        s, sp = spearmanr(merged["accuracy_percent"], merged[column])
        rows.append([label, p, pp, s, sp])
    return merged, pd.DataFrame(rows, columns=["Variable", "Pearson r", "Pearson p-value", "Spearman rho", "Spearman p-value"])
