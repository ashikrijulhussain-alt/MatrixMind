import numpy as np
import pytest
from matrixmind.decomposition import low_rank_approximation, svd


def test_svd_reconstructs_matrix():
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    result = svd(a)
    assert np.allclose((result.u * result.singular_values) @ result.vt, a)


def test_rank_two_diagonal_approximation_error():
    result = low_rank_approximation(np.diag([4.0, 2.0, 1.0]), 2)
    assert result.frobenius_error == pytest.approx(1.0)
    assert result.spectral_error == pytest.approx(1.0)


def test_invalid_rank_rejected():
    with pytest.raises(ValueError):
        low_rank_approximation(np.eye(2), 3)
