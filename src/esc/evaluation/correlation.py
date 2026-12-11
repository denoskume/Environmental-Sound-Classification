"""Exploratory AudioSet metadata correlations across the 50 classes."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def correlate(classwise, metadata_path):
    metadata = pd.read_csv(metadata_path)
    merged = classwise.assign(esc50_key=classwise.true_class.str.strip().str.lower().str.replace(" ", "_").str.replace("-", "_")).merge(metadata, on="esc50_key", how="left", validate="one_to_one")
    if len(merged) != 50 or merged["AudioSet Label"].isna().any():
        raise ValueError("AudioSet mapping must cover all 50 ESC-50 classes")
    merged["log10_AudioSet_Videos"] = np.log10(merged["AudioSet Videos"])
    rows = []
    for label, column in [("AudioSet Quality (%)", "AudioSet Quality (%)"), ("log10(AudioSet Videos)", "log10_AudioSet_Videos")]:
        p, pp = pearsonr(merged["accuracy_percent"], merged[column])
        s, sp = spearmanr(merged["accuracy_percent"], merged[column])
        rows.append([label, p, pp, s, sp])
    return merged, pd.DataFrame(rows, columns=["Variable", "Pearson r", "Pearson p-value", "Spearman rho", "Spearman p-value"])
