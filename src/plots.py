"""Ploting helper functions"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.fields import GPSampleField, grid
from src.gp import ExactGP


def heatmap(ax, values, n, title="", cmap="viridis", vmin=None, vmax=None):
    """Draw values on an n x n grid (made by fields.grid(n)) as an image on ax."""
    im = ax.imshow(
        values.reshape(n, n),
        origin="lower",
        extent=(0, 1, 0, 1),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set(title=title, xlabel="x", ylabel="y")
    plt.colorbar(im, ax=ax, shrink=0.8)
    return im


def plot_maps(truth, mean, var, n, path=None, suptitle=""):
    """True field, predicted mean, and predicted variance side by side (all on grid(n)).

    truth and mean use the same color scale for easy comparison.
    path (optional) is an (N, 2) array of visited points drawn on every panel.
    """
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    lo, hi = truth.min(), truth.max()
    heatmap(axes[0], truth, n, "true field", vmin=lo, vmax=hi)
    heatmap(axes[1], mean, n, "predicted mean", vmin=lo, vmax=hi)
    heatmap(axes[2], var, n, "predicted variance", cmap="magma")
    if path is not None:
        for ax in axes:
            ax.plot(path[:, 0], path[:, 1], "w.-", ms=3, lw=0.8)
    fig.suptitle(suptitle)
    return fig


def demo_lengthscales():
    """One field (seed 0) at three lengthscales."""
    n = 100
    X = grid(n)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, ls in zip(axes, (0.08, 0.15, 0.3)):
        field = GPSampleField(np.random.default_rng(0), lengthscale=ls)
        heatmap(ax, field.value(X), n, title=f"lengthscale {ls}")
    fig.tight_layout()
    return fig


def demo_gp():
    """Show the exact GP learned when a robot flies a wavy path."""
    rng = np.random.default_rng(0)
    field = GPSampleField(rng)
    t = np.linspace(0.05, 0.95, 40)
    path = np.column_stack([t, 0.5 + 0.3 * np.sin(2 * np.pi * t)])
    y = field.value(path) + 0.05 * rng.standard_normal(len(path))
    gp = ExactGP(0.15, 1.0, 0.05**2)
    gp.add_data(path, y)
    n = 100
    X = grid(n)
    truth, mean = field.value(X), gp.mean(X)
    rmse = np.sqrt(np.mean((mean - truth) ** 2))
    title = f"Exact GP, 40 readings along a path (RMSE {rmse:.2f})"
    return plot_maps(truth, mean, gp.var(X), n, path, title)


# Run these plot demos from repo root:  python -m src.plots
#    -> figures/field.png and figures/gp_path.png
if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    demo_lengthscales().savefig("figures/field.png", dpi=150)
    demo_gp().savefig("figures/gp_path.png", dpi=150)
    print("wrote figures/field.png and figures/gp_path.png")
