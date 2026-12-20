import numpy as np
import pytest
from matrixmind.spectral import power_iteration, symmetric_eigendecomposition


def test_symmetric_eigendecomposition_reconstructs_matrix():
    a = np.array([[4.0, 1.0], [1.0, 3.0]])
    result = symmetric_eigendecomposition(a)
    assert np.allclose((result.eigenvectors * result.eigenvalues) @ result.eigenvectors.T, a)
    assert result.residual_norm < 1e-10


def test_power_iteration_finds_dominant_eigenvalue():
    result = power_iteration(np.diag([5.0, 2.0, 1.0]), initial_vector=[1.0, 0.5, 0.25])
    assert result.converged
    assert result.eigenvalue == pytest.approx(5.0, abs=1e-8)
    assert result.residual_norm < 1e-8


def test_eigendecomposition_rejects_non_symmetric_matrix():
    with pytest.raises(ValueError, match="symmetric"):
        symmetric_eigendecomposition([[1.0, 2.0], [0.0, 1.0]])
