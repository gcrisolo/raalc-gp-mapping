"""Ploting helper functions"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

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
    """Run a mission and plot paths over truth, RMSE, and each robot's map.

    Crosses on a robot's mean panel represent the sites it has received (colored by sender).
    """
    from src.sim import fused_map

    cfg, field, paths = result["cfg"], result["field"], result["paths"]
    M = cfg.n_robots
    X = grid(n)
    truth = field.value(X)
    lo, hi = truth.min(), truth.max()

    fig, axes = plt.subplots(
        2, M + 1, figsize=(4.3 * (M + 1), 7.5), layout="constrained"
    )

    # Left col: where robots went and how the team error fell
    heatmap(axes[0, 0], truth, n, "true field + paths", vmin=lo, vmax=hi)
    for i in range(M):
        axes[0, 0].plot(
            paths[:, i, 0], paths[:, i, 1], lw=1.2, color=f"C{i}", label=f"robot {i}"
        )
    axes[0, 0].legend(fontsize=7, loc="upper right")
    axes[1, 0].plot(result["rmse"])
    axes[1, 0].set(xlabel="step", ylabel="team RMSE", title="team RMSE")

    # One col per M robots showing its fused map and the sites it received on top
    for j in range(M):
        mean, var = fused_map(
            j, X, result["models"], result["caches"], result["pooled"]
        )
        heatmap(axes[0, j + 1], mean, n, f"robot {j} fused mean", vmin=lo, vmax=hi)
        heatmap(
            axes[1, j + 1],
            var,
            n,
            f"robot {j} fused variance",
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
        )
        # Unpacks each dict entry
        # .items() gives (key, value) pairs where:
        # - key is   (sender, idx)
        # - value is (x, y, v)
        for (sender, _), (x, _, _) in result["caches"][j].items():
            axes[0, j + 1].plot(x[0], x[1], "x", color=f"C{sender}", ms=5, mew=1.5)

    fig.suptitle(
        f"{M} robots, {cfg.steps} steps, policy: {cfg.policy} (seed {cfg.seed})"
    )
    return fig


def plot_rmse_compare(results):
    """Team RMSE over time with one curve per mission (e.g. one per policy, same seed)."""
    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    for r in results:
        ax.plot(r["rmse"], label=r["cfg"].policy)
    ax.set(xlabel="step", ylabel="team RMSE", title=f"seed {results[0]['cfg'].seed}")
    ax.legend()
    return fig


def plot_rate_distortion(rows, slots=None):
    """Map error vs. payload bytes per robot per round

    slots (optional) keeps only the missions run with that slot mode.

    x-axis is the average payload bytes each robot broadcasts per round,
    where more sites per packet means larger k means that shows up further to the right.
    y-axis is map error (RMSE vs true field), where lower is better.

    There are two panels:
    - Left panel (AUC): error avged. over whole mission
    - Right panel: final step error

    Error bars are 95% confidence intervals of the mean across the 10 seeds.

    Two gray lines are the bounds:
    - position_only (dashed): nothing is shared (worst-case)
    - centralized_oracle: optimal solution (best-case)
    """
    from src.mission_sweep import K_POLICIES, mean_ci  # local import: avoids a cycle

    if slots is not None:
        rows = [r for r in rows if r["cfg"].get("slots", "moving") == slots]

    def select(policy, k=None):
        return [
            r
            for r in rows
            if r["cfg"]["policy"] == policy and (k is None or r["cfg"]["k"] == k)
        ]

    metrics = {
        "AUC (mean RMSE over the mission)": lambda r: np.mean(r["rmse"]),
        "final RMSE": lambda r: r["rmse"][-1],
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (ylabel, metric) in zip(axes, metrics.items()):
        for n, policy in enumerate(K_POLICIES):
            ks = sorted({r["cfg"]["k"] for r in select(policy)})
            points = []
            for k in ks:
                rs = select(policy, k)
                b = np.mean([r["bytes_per_robot"] for r in rs])
                points.append((b, *mean_ci([metric(r) for r in rs])))
            b, m, ci = np.array(points).T
            ax.errorbar(
                b, m, yerr=ci, marker="o", capsize=3, color=f"C{n}", label=policy
            )
        rs = select("full_share")
        b = np.mean([r["bytes_per_robot"] for r in rs])
        m, ci = mean_ci([metric(r) for r in rs])
        ax.errorbar(
            b, m, yerr=ci, marker="s", capsize=3, color="C3", label="full_share"
        )
        for policy, ls in (("position_only", "--"), ("centralized_oracle", ":")):
            m, _ = mean_ci([metric(r) for r in select(policy)])
            ax.axhline(m, color="gray", ls=ls, label=policy)
        ax.set(xlabel="payload bytes per robot per round", ylabel=ylabel)
    axes[0].legend(fontsize=7)
    mode = "" if slots is None else f", {slots} slots"
    fig.suptitle(f"Rate-distortion ({len(select('full_share'))} seeds{mode})")
    return fig


def plot_slot_ablation(rows):
    """Final RMSE and final NLPD vs. payload bytes, moving slots (dashed, hollow)
    vs. stable slots (solid, filled), for every policy that sends sites.

    Error bars are 95% confidence intervals of the mean across seeds.
    position_only and centralized_oracle do not depend on the slot mode.
    """
    from src.mission_sweep import K_POLICIES, mean_ci  # local import: avoids a cycle

    def select(slots, policy, k=None):
        return [
            r
            for r in rows
            if r["cfg"]["slots"] == slots
            and r["cfg"]["policy"] == policy
            and (k is None or r["cfg"]["k"] == k)
        ]

    metrics = {
        "final RMSE": lambda r: r["rmse"][-1],
        "final NLPD": lambda r: r["nlpd"][-1],
    }
    styles = {
        "moving": dict(ls="--", mfc="white"),
        "stable": dict(ls="-"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for ax, (ylabel, metric) in zip(axes, metrics.items()):
        for slots, style in styles.items():
            for n, policy in enumerate(K_POLICIES):
                ks = sorted({r["cfg"]["k"] for r in select(slots, policy)})
                points = []
                for k in ks:
                    rs = select(slots, policy, k)
                    b = np.mean([r["bytes_per_robot"] for r in rs])
                    points.append((b, *mean_ci([metric(r) for r in rs])))
                b, m, ci = np.array(points).T
                ax.errorbar(
                    b,
                    m,
                    yerr=ci,
                    marker="o",
                    capsize=3,
                    color=f"C{n}",
                    label=f"{policy} ({slots})",
                    **style,
                )
            rs = select(slots, "full_share")
            b = np.mean([r["bytes_per_robot"] for r in rs])
            m, ci = mean_ci([metric(r) for r in rs])
            ax.errorbar(
                b,
                m,
                yerr=ci,
                marker="s",
                capsize=3,
                color="C3",
                label=f"full_share ({slots})",
                **style,
            )
        for policy, ls in (("position_only", "--"), ("centralized_oracle", ":")):
            m, _ = mean_ci([metric(r) for r in select("stable", policy)])
            ax.axhline(m, color="gray", ls=ls, label=policy)
        ax.set(xscale="log", xlabel="payload bytes per robot per round (log)", ylabel=ylabel)
        ax.set_xticks([10, 20, 50, 100, 200, 500], labels=["10", "20", "50", "100", "200", "500"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
    axes[1].legend(fontsize=7, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    n_seeds = len(select("stable", "full_share"))
    fig.suptitle(f"Slot identity ablation ({n_seeds} seeds): moving (dashed) vs stable (solid)")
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
if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    demo_lengthscales().savefig("figures/field.png", dpi=150)
    demo_gp().savefig("figures/gp_path.png", dpi=150)

    # If plots.py imports sim at top and sim.py later needs
    # to import plots.py, that would be bad, so just
    # do a local import here
    from src.policies import POLICIES
    from src.sim import SimConfig, run  # local import, as in plot_mission

    results = [run(SimConfig(policy=p)) for p in tqdm(POLICIES, desc="missions")]
    for r in tqdm(results, desc="mission plots"):
        plot_mission(r).savefig(f"figures/mission_{r['cfg'].policy}.png", dpi=150)
    plot_rmse_compare(results).savefig("figures/rmse_compare.png", dpi=150)
    print(
        "wrote figures/field.png, gp_path.png, mission_<policy>.png, rmse_compare.png"
    )
