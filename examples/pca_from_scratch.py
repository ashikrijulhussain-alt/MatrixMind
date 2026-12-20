"""Demonstrate PCA on a reproducible synthetic dataset."""
import numpy as np
from matrixmind.dimensionality import PCA

rng = np.random.default_rng(7)
latent = rng.normal(size=(300, 2))
mixing = np.array([[2.0, 0.2, 1.0], [0.1, 1.0, -0.5]])
data = latent @ mixing + 0.05 * rng.normal(size=(300, 3))
model = PCA(n_components=2).fit(data)
scores = model.transform(data)
reconstructed = model.inverse_transform(scores)
print("Explained variance ratio:", model.explained_variance_ratio_)
print("Reduced shape:", scores.shape)
print("Reconstruction RMSE:", np.sqrt(np.mean((data - reconstructed) ** 2)))
