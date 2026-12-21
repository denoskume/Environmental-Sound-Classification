"""Verify the PCA mathematics and input validation."""
import numpy as np
import pytest
from esc.evaluation.projection import project_embeddings


def test_pca_geometry():
    """Check centering, orthogonality and variance against the covariance spectrum."""
    rng = np.random.default_rng(42)
    values = rng.normal(size=(100, 8))
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    scores, ratio = project_embeddings(values)
    eigenvalues = np.linalg.eigvalsh(np.cov(values, rowvar=False))[::-1]
    np.testing.assert_allclose(ratio, eigenvalues[:2]/eigenvalues.sum(), atol=1e-12)
    np.testing.assert_allclose(scores.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cov(scores, rowvar=False), np.diag(eigenvalues[:2]), atol=1e-12)


@pytest.mark.parametrize("values", [np.ones((4, 3)), np.array([[1., 0.], [1., 0.]]),
                                   np.array([[np.nan, 0.], [0., 1.]])])
def test_invalid_embeddings(values):
    """Reject invalid input before calculating principal components."""
    with pytest.raises(ValueError):
        project_embeddings(values)
