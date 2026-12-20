"""Demonstrate truncated SVD and reconstruction error."""
import numpy as np
from matrixmind.decomposition import low_rank_approximation, svd

A = np.diag([3.0, 2.0, 0.5])
print("Singular values:", svd(A).singular_values)
for k in (1, 2, 3):
    result = low_rank_approximation(A, k)
    print(f"rank={k}: Frobenius error={result.frobenius_error:.6f}; spectral error={result.spectral_error:.6f}")
