"""Principal component analysis of audio embeddings.

Problem
-------
Inspect the structure of the acoustic representation, beyond sample counts.

Approach
--------
Center the normalized CLAP embeddings and use a full singular value
decomposition to obtain the two directions of maximum variance.

Workflow
--------
Validate the embedding matrix, calculate principal components, orient
component signs consistently and report explained variance ratios.
"""
import numpy as np


def project_embeddings(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project audio embeddings onto two principal components.

    Parameters
    ----------
    embeddings : ndarray
        Finite matrix with one normalized audio embedding per recording.

    Returns
    -------
    coordinates : ndarray
        Two centered principal-component scores per recording.
    variance_ratio : ndarray
        Fraction of total embedding variance explained by each component.

    Notes
    -----
    PCA is unsupervised. Class labels are used only when plotting the scores.
    """
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 2 or not np.isfinite(values).all():
        raise ValueError("Expected a finite embedding matrix with at least two rows and features.")
    if not np.allclose(np.linalg.norm(values, axis=1), 1.0, atol=1e-5, rtol=0):
        raise ValueError("Expected L2-normalized embeddings.")
    centered = values - values.mean(axis=0)
    u, singular, vt = np.linalg.svd(centered, full_matrices=False)
    variance = singular ** 2
    if variance.sum() <= 0:
        raise ValueError("Embeddings have no measurable variance.")
    # Fix the arbitrary PCA sign using the largest absolute loading.
    anchors = np.argmax(np.abs(vt[:2]), axis=1)
    signs = np.sign(vt[np.arange(2), anchors])
    coordinates = u[:, :2] * singular[:2] * signs
    return coordinates, variance[:2] / variance.sum()
