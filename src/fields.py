"""Ground-truth fields on unit square [0, 1]^2."""

import numpy as np


class GPSampleField:
    """A smooth random field: one draw from a zero-mean GP with an SE kernel.

    Built from random Fourier features: a sum of many cosine waves with random
    directions, frequencies and phases. With frequencies drawn from
    N(0, 1/lengthscale^2), the sum behaves like a GP sample with kernel
        k(x, x') = exp(-|x - x'|^2 / (2 * lengthscale^2))   (signal variance 1).
    The field is fixed by the rng and defined at any point
    See (Rahimi & Recht, 2007) for GP sampling from random Fourier features
    """

    def __init__(
        self, rng: np.random.Generator, lengthscale: float = 0.15, n_features: int = 800
    ):
        self.lengthscale = lengthscale
        # wave directions + freqs
        self.W = rng.standard_normal((n_features, 2)) / lengthscale
        # wave phases
        self.b = rng.uniform(0.0, 2 * np.pi, n_features)
        # wave amplitudes
        self.a = rng.standard_normal(n_features) * np.sqrt(2.0 / n_features)

    def value(self, X: np.ndarray) -> np.ndarray:
        """Noise-free field at points X. shape (n, 2) -> (n,)."""
        return np.cos(X @ self.W.T + self.b) @ self.a


def grid(n: int) -> np.ndarray:
    """n x n evenly spaced points covering [0, 1]^2 with shape (n*n, 2)

    Use values.reshape(n, n) to get an image with rows=y, cols=x
    """
    axis = np.linspace(0.0, 1.0, n)
    xx, yy = np.meshgrid(axis, axis)
    return np.column_stack([xx.ravel(), yy.ravel()])
