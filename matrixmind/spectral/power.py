"""Power iteration for estimating a dominant eigenpair of a symmetric matrix."""
from dataclasses import dataclass

import numpy as np

from matrixmind._validation import as_float_matrix, as_float_vector


@dataclass(frozen=True)
class PowerIterationResult:
    eigenvalue: float
    eigenvector: np.ndarray
    iterations: int
    residual_norm: float
    converged: bool


def power_iteration(
    matrix: object,
    *,
    initial_vector: object | None = None,
    max_iterations: int = 1000,
    tolerance: float = 1e-10,
) -> PowerIterationResult:
    """Estimate a dominant eigenpair of a real symmetric matrix.

    Convergence requires a suitable separation in eigenvalue magnitude and
    a starting vector with a component in the dominant eigenspace.
    """
    array = as_float_matrix(matrix)
    if array.shape[0] != array.shape[1]:
        raise ValueError("matrix must be square.")
    if not np.allclose(array, array.T, rtol=1e-10, atol=1e-12):
        raise ValueError("matrix must be symmetric.")
    if max_iterations < 1 or tolerance <= 0:
        raise ValueError("max_iterations and tolerance must be positive.")

    n = array.shape[0]
    vector = (
        np.ones(n, dtype=float)
        if initial_vector is None
        else as_float_vector(initial_vector, name="initial_vector")
    )
    if vector.size != n:
        raise ValueError("initial_vector length must match matrix size.")
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("initial_vector must be non-zero.")
    vector = vector / norm

    for iteration in range(1, max_iterations + 1):
        product = array @ vector
        product_norm = np.linalg.norm(product)
        if product_norm == 0:
            return PowerIterationResult(0.0, vector, iteration, 0.0, True)
        vector = product / product_norm
        eigenvalue = float(vector @ array @ vector)
        residual = float(np.linalg.norm(array @ vector - eigenvalue * vector))
        if residual <= tolerance:
            return PowerIterationResult(
                eigenvalue, vector, iteration, residual, True
            )

    eigenvalue = float(vector @ array @ vector)
    residual = float(np.linalg.norm(array @ vector - eigenvalue * vector))
    return PowerIterationResult(
        eigenvalue, vector, max_iterations, residual, False
    )
