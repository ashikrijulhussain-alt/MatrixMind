"""Singular value decomposition and truncated reconstruction."""
from dataclasses import dataclass
import numpy as np
from matrixmind._validation import as_float_matrix


@dataclass(frozen=True)
class SVDResult:
    """Reduced singular value decomposition A = U diag(s) V.T."""
    u: np.ndarray
    singular_values: np.ndarray
    vt: np.ndarray


@dataclass(frozen=True)
class LowRankResult:
    """Truncated SVD reconstruction and error diagnostics."""
    approximation: np.ndarray
    rank: int
    frobenius_error: float
    spectral_error: float


def svd(matrix: object) -> SVDResult:
    """Compute reduced SVD using NumPy's LAPACK-backed routine."""
    u, values, vt = np.linalg.svd(as_float_matrix(matrix), full_matrices=False)
    return SVDResult(u, values, vt)


def low_rank_approximation(matrix: object, rank: int) -> LowRankResult:
    """Compute the rank-k truncated SVD (Eckart–Young–Mirsky approximation)."""
    array = as_float_matrix(matrix)
    maximum_rank = min(array.shape)
    if not isinstance(rank, int) or isinstance(rank, bool):
        raise TypeError("rank must be an integer.")
    if not 1 <= rank <= maximum_rank:
        raise ValueError(f"rank must be between 1 and {maximum_rank}.")
    result = svd(array)
    approximation = (result.u[:, :rank] * result.singular_values[:rank]) @ result.vt[:rank]
    difference = array - approximation
    return LowRankResult(approximation, rank,
                         float(np.linalg.norm(difference, ord="fro")),
                         float(np.linalg.norm(difference, ord=2)))
