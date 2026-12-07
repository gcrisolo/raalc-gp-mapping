"""Gaussian process regression with fixed hyperparams (NumPy, float64)."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular


def se_kernel(A, B, lengthscale, signal_var):
    """Squared-exponential kernel: K[i, j] = signal_var * exp(-|a_i - b_j|^2 / (2*l^2)).

    A is (n, 2), B is (m, 2), result is (n, m).
    lengthscale can be one number, or one per input dimension (ARD)
    ARD = automatic relevance determination
    """
    A = A / lengthscale
    B = B / lengthscale
    sq_dist = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2.0 * A @ B.T
    return signal_var * np.exp(-0.5 * np.maximum(sq_dist, 0.0))


class ExactGP:
    """GP regression on all of its data, with fixed hyperparams.

    Used as a centralized oracle on all robots' pooled data.
    Also can be used as each robot's local model (instead of sparse GP)
    """

    def __init__(self, lengthscale, signal_var, noise_var, prior_mean=0.0):
        self.lengthscale = lengthscale
        self.signal_var = signal_var
        self.noise_var = noise_var
        self.prior_mean = prior_mean
        # Measurement locations (N, 2)
        self.X = np.zeros((0, 2))
        # Measured values (N,)
        self.y = np.zeros(0)

    def kernel(self, A, B):
        return se_kernel(A, B, self.lengthscale, self.signal_var)

    def add_data(self, X, y):
        """Append measurements (X is (n, 2), y is (n,)) and refit."""
        self.X = np.vstack([self.X, X])
        self.y = np.concatenate([self.y, y])
        K = self.kernel(self.X, self.X) + self.noise_var * np.eye(len(self.X))
        self.L = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.L, self.y - self.prior_mean)

    def _whiten(self, X):
        """L^-1 K(data, X) internal helper function.

        Re-expresses how the data relates to X in coords where
        the measurements are independent
        """
        return solve_triangular(self.L[0], self.kernel(self.X, X), lower=True)

    def mean(self, X):
        """Posterior mean of f at X (n, 2) -> (n,)."""
        # If no data collected, the posterior is the prior
        if len(self.X) == 0:
            return np.full(len(X), self.prior_mean)
        # Best guess at X.
        # prior mean plus each measurement's weight (alpha)
        # times how related that measurement is to X (the kernel)
        # If sampling far from all data, kernel ~0, guess close to prior
        return self.prior_mean + self.kernel(X, self.X) @ self.alpha

    def cov(self, A, B):
        """Posterior covariance of f between A (n, 2) and B (m, 2) -> (n, m).

        How uncertain the field is, and how the uncertainties at A and B move together.
        From prior kernel, subtracts information gain from data.
        """
        if len(self.X) == 0:
            return self.kernel(A, B)
        return self.kernel(A, B) - self._whiten(A).T @ self._whiten(B)

    def var(self, X):
        """Posterior variance of f at X (n, 2) -> (n,).

        Same as diag(cov(X, X)) but much cheaper since it never builds the n x n matrix.
        """
        if len(self.X) == 0:
            return np.full(len(X), self.signal_var)
        V = self._whiten(X)
        # Take element-wise max in case rounding causes a tiny negative variance
        return np.maximum(self.signal_var - (V**2).sum(0), 0.0)
