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


def plot_mission(result, n=100):
    """Run a mission and plot paths over truth, RMSE, and each robot's map."""
    cfg, field, paths = result["cfg"], result["field"], result["paths"]
    M = cfg.n_robots
    X = grid(n)
    truth = field.value(X)
    lo, hi = truth.min(), truth.max()
    # matplotlib's 10 standard distinct colors
    colors = plt.get_cmap("tab10").colors

    fig, axes = plt.subplots(
        2, M + 1, figsize=(4.3 * (M + 1), 7.5), layout="constrained"
    )

    # Left col: where robots went and how the team error fell
    heatmap(axes[0, 0], truth, n, "true field + paths", vmin=lo, vmax=hi)
    for i in range(M):
        axes[0, 0].plot(
            paths[:, i, 0], paths[:, i, 1], lw=1.2, color=colors[i], label=f"robot {i}"
        )
    axes[0, 0].legend(fontsize=7, loc="upper right")
    axes[1, 0].plot(result["rmse"])
    axes[1, 0].set(xlabel="step", ylabel="team RMSE", title="team RMSE")

    # One col per M robots showing its own map (mean + uncertainty)
    for i, gp in enumerate(result["models"]):
        heatmap(axes[0, i + 1], gp.mean(X), n, f"robot {i} mean", vmin=lo, vmax=hi)
        heatmap(
            axes[1, i + 1],
            gp.var(X),
            n,
            f"robot {i} variance",
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
        )

    fig.suptitle(f"{M} robots, {cfg.steps} steps, no communication (seed {cfg.seed})")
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

    # If plots.py imports sim at top and sim.py later needs
    # to import plots.py, that would be bad, so just
    # do a local import here
    from src.sim import SimConfig, run

    plot_mission(run(SimConfig())).savefig("figures/mission.png", dpi=150)

    print("wrote figures/field.png, figures/gp_path.png, figures/mission.png")
