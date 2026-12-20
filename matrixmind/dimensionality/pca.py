"""Principal component analysis using the SVD formulation."""
import numpy as np
from matrixmind._validation import as_float_matrix


class PCA:
    """PCA estimator; input convention is samples by features."""
    def __init__(self, n_components: int):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.singular_values_ = None

    def fit(self, data: object):
        array = as_float_matrix(data, name="data")
        if array.shape[0] < 2:
            raise ValueError("PCA requires at least two samples.")
        if not isinstance(self.n_components, int) or not 1 <= self.n_components <= min(array.shape):
            raise ValueError("n_components must be between 1 and min(data.shape).")
        self.mean_ = array.mean(axis=0)
        centered = array - self.mean_
        _, values, vt = np.linalg.svd(centered, full_matrices=False)
        variances = values**2 / (array.shape[0] - 1)
        total = float(variances.sum())
        ratios = variances / total if total > 0 else np.zeros_like(variances)
        self.components_ = vt[:self.n_components]
        self.singular_values_ = values[:self.n_components]
        self.explained_variance_ = variances[:self.n_components]
        self.explained_variance_ratio_ = ratios[:self.n_components]
        return self

    def _check_fitted(self):
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCA must be fitted before transform or inverse_transform.")

    def transform(self, data: object) -> np.ndarray:
        self._check_fitted()
        array = as_float_matrix(data, name="data")
        if array.shape[1] != self.mean_.size:
            raise ValueError("data feature count does not match fitted PCA.")
        return (array - self.mean_) @ self.components_.T

    def inverse_transform(self, transformed: object) -> np.ndarray:
        self._check_fitted()
        scores = as_float_matrix(transformed, name="transformed")
        if scores.shape[1] != self.components_.shape[0]:
            raise ValueError("transformed feature count does not match PCA components.")
        return scores @ self.components_ + self.mean_
