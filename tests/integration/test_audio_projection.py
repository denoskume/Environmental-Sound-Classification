"""Check the published audio projection and its dashboard chart."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

from app.charts import audio_pca, PAIR_HEIGHT
from esc.config import REFERENCE_DIR
from esc.evaluation.diagnostics import annotate, GROUPS

ROOT = Path(__file__).resolve().parents[2]


def test_projection_evidence():
    """Check projection provenance, class coverage and the coordinates displayed by Plotly."""
    path = REFERENCE_DIR / "esc50_audio_pca.csv"
    report = json.loads((ROOT / "reference/validation/audio_pca.json").read_text())
    data = pd.read_csv(path)
    reference = annotate(pd.read_csv(REFERENCE_DIR / "predictions_best_prompt.csv"))
    cols = ["filename", "true_class", "family", "fold", "target"]
    pd.testing.assert_frame_equal(data[cols].sort_values("filename").reset_index(drop=True),
                                  reference[cols].sort_values("filename").reset_index(drop=True))
    assert report["samples"] == len(data) == 2000
    assert report["projection_sha256"] == sha256(path.read_bytes()).hexdigest()
    ratio = np.array(report["explained_variance_ratio"])
    assert 0 < ratio[1] <= ratio[0] and ratio.sum() <= 1
    scores = data[["pc1", "pc2"]].to_numpy()
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(scores.mean(axis=0), 0, atol=1e-10)
    cov = np.cov(scores, rowvar=False)
    assert abs(cov[0, 1]) < 1e-10
    np.testing.assert_allclose(cov[0, 0]/cov[1, 1], ratio[0]/ratio[1], rtol=1e-8)
    figure = audio_pca(data, ratio.tolist())
    assert len(figure.data) == len(GROUPS)
    assert all(len(trace.x) == 400 for trace in figure.data)
    assert figure.layout.height == PAIR_HEIGHT
    assert figure.layout.xaxis.title.text == f"PC1 ({ratio[0]:.1%})"
    assert figure.layout.yaxis.title.text == f"PC2 ({ratio[1]:.1%})"
