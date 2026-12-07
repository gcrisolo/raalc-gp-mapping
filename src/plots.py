"""Ploting helper functions"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.fields import GPSampleField, grid


def heatmap(ax, values, n, title="", cmap="viridis"):
    """Draw values on an n x n grid (made by fields.grid(n)) as an image on ax."""
    im = ax.imshow(values.reshape(n, n), origin="lower", extent=(0, 1, 0, 1), cmap=cmap)
    ax.set(title=title, xlabel="x", ylabel="y")
    plt.colorbar(im, ax=ax, shrink=0.8)
    return im


# Run from repo root as python -m src.plots
# Draws one field at 3 lengthscales (same seed) to show how
# lengthscale changes the field
if __name__ == "__main__":
    n = 100
    X = grid(n)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, ls in zip(axes, (0.08, 0.15, 0.3)):
        field = GPSampleField(np.random.default_rng(0), lengthscale=ls)
        heatmap(ax, field.value(X), n, title=f"lengthscale {ls}")
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/field.png", dpi=150)
    print("wrote figures/field.png")
