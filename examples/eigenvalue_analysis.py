"""Demonstrate symmetric eigendecomposition and power iteration."""
import numpy as np
from matrixmind.spectral import power_iteration, symmetric_eigendecomposition

A = np.array([[4.0, 1.0], [1.0, 3.0]])
result = symmetric_eigendecomposition(A)
dominant = power_iteration(A, initial_vector=np.array([1.0, 0.25]))
print("Eigenvalues:", result.eigenvalues)
print("Eigenvectors (columns):\n", result.eigenvectors)
print("Decomposition residual:", result.residual_norm)
print("Power iteration:", dominant)
