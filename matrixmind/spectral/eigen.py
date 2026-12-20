"""Eigenvalue routines with explicit mathematical assumptions."""
from dataclasses import dataclass
import numpy as np
from matrixmind._validation import as_float_matrix


@dataclass(frozen=True)
class EigenResult:
    """Eigendecomposition of a real symmetric matrix."""
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    residual_norm: float


def symmetric_eigendecomposition(matrix: object, *, sort: bool = True) -> EigenResult:
    """Compute A = Q diag(lambda) Q.T for a real symmetric matrix."""
    array = as_float_matrix(matrix)
    if array.shape[0] != array.shape[1]:
        raise ValueError("matrix must be square.")
    if not np.allclose(array, array.T, rtol=1e-10, atol=1e-12):
        raise ValueError("matrix must be symmetric.")
    values, vectors = np.linalg.eigh(array)
    if sort:
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
    residual = np.linalg.norm(array @ vectors - vectors * values, ord="fro")
    return EigenResult(values, vectors, float(residual))
