import numpy as np
import pytest
from matrixmind.dimensionality import PCA


def test_pca_transform_and_inverse_shapes():
    data = np.random.default_rng(12).normal(size=(100, 3))
    model = PCA(n_components=2).fit(data)
    scores = model.transform(data)
    reconstructed = model.inverse_transform(scores)
    assert scores.shape == (100, 2)
    assert reconstructed.shape == data.shape
    assert model.explained_variance_ratio_.shape == (2,)


def test_pca_requires_fit():
    with pytest.raises(RuntimeError):
        PCA(1).transform([[1.0, 2.0]])


def test_pca_requires_two_samples():
    with pytest.raises(ValueError):
        PCA(1).fit([[1.0, 2.0]])
