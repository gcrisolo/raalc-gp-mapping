"""Ploting helper functions"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
from tqdm import tqdm

from src.fields import GPSampleField, grid
from src.gp import ExactGP

# One color (and line style) per policy, shared by every figure that compares
# policies, so a policy looks the same on every plot and slide.
POLICY_STYLES = {
    "position_only": dict(color="gray", ls="--"),
    "k_sites_random": dict(color="C0"),
    "k_sites_ALC_prior": dict(color="C1"),
    "k_sites_ALC_path": dict(color="C2"),
    "k_sites_evenly_spaced": dict(color="C4"),
    "k_sites_recent_window": dict(color="C5"),
    "k_sites_most_recent": dict(color="C6"),
    "full_share": dict(color="C3"),
    "centralized_oracle": dict(color="gray", ls=":"),
}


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


def _talk_note(cfg):
    """'talk every x steps' for a SimConfig or its asdict (missing = every step)."""
    x = cfg.get("comm_every", 1) if isinstance(cfg, dict) else cfg.comm_every
    return "talk every step" if x == 1 else f"talk every {x} steps"


def plot_rmse_compare(results):
    """Team RMSE over time with one curve per mission (e.g. one per policy, same seed)."""
    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    for r in results:
        policy = r["cfg"].policy
        ax.plot(r["rmse"], label=policy, **POLICY_STYLES.get(policy, {}))
    cfg = results[0]["cfg"]
    ax.set(
        xlabel="step", ylabel="team RMSE", title=f"seed {cfg.seed}, {_talk_note(cfg)}"
    )
    ax.legend()
    return fig


def plot_rate_distortion(rows, slots=None):
    """Map error vs. payload bytes per robot per step

    slots (optional) keeps only the missions run with that slot mode.

    x-axis is the average payload bytes each robot broadcasts per step (silent
    steps count as 0 under the comm_every rate limit),
    where more sites per packet means larger k means that shows up further to the right.
    y-axis is map error (RMSE vs true field), where lower is better.

    There are three panels:
    - Left panel (AUC): error avged. over whole mission
    - Middle panel: final step error
    - Right panel: final RMSE minus same-paths bound (0 means nothing lost to byte budget)

    Error bars are 95% confidence intervals of the mean across the 10 seeds.

    Two gray lines are the bounds:
    - position_only (dashed): nothing is shared (worst-case)
    - centralized_oracle (dotted): talks every step (not a bound, as its paths will differ)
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
        "final RMSE gap to same-paths bound": lambda r: (
            r["rmse"][-1] - r["rmse_pooled"][-1]
        ),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    for ax, (ylabel, metric) in zip(axes, metrics.items()):
        for policy in K_POLICIES:
            ks = sorted({r["cfg"]["k"] for r in select(policy)})
            points = []
            for k in ks:
                rs = select(policy, k)
                b = np.mean([r["bytes_per_robot"] for r in rs])
                points.append((b, *mean_ci([metric(r) for r in rs])))
            b, m, ci = np.array(points).T
            ax.errorbar(
                b,
                m,
                yerr=ci,
                marker="o",
                capsize=3,
                label=policy,
                **POLICY_STYLES[policy],
            )
        rs = select("full_share")
        b = np.mean([r["bytes_per_robot"] for r in rs])
        m, ci = mean_ci([metric(r) for r in rs])
        ax.errorbar(
            b,
            m,
            yerr=ci,
            marker="s",
            capsize=3,
            label="full_share",
            **POLICY_STYLES["full_share"],
        )
        # Reference lines to draw on the panel (gap panel gets black line at
        # 0 because oracle's gap is 0 by def'n)
        refs = [("position_only", "--", "position_only")]
        if "gap" in ylabel:
            # 0 means nothing is lost to the byte budget
            ax.axhline(0, color="black", lw=0.8)
        else:
            refs.append(("centralized_oracle", ":", "centralized (talks every step)"))
        for policy, ls, label in refs:
            m, _ = mean_ci([metric(r) for r in select(policy)])
            ax.axhline(m, color="gray", ls=ls, label=label)
        ax.set(xlabel="payload bytes per robot per step", ylabel=ylabel)
    axes[0].legend(fontsize=7)
    mode = "" if slots is None else f", {slots} slots"
    fig.suptitle(
        f"Rate-distortion ({len(select('full_share'))} seeds{mode}, "
        f"{_talk_note(rows[0]['cfg'])})"
    )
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
            for policy in K_POLICIES:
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
                    color=POLICY_STYLES[policy]["color"],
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
                color=POLICY_STYLES["full_share"]["color"],
                label=f"full_share ({slots})",
                **style,
            )
        for policy, ls in (("position_only", "--"), ("centralized_oracle", ":")):
            m, _ = mean_ci([metric(r) for r in select("stable", policy)])
            ax.axhline(m, color="gray", ls=ls, label=policy)
        ax.set(
            xscale="log", xlabel="payload bytes per robot per step (log)", ylabel=ylabel
        )
        lo, hi = ax.get_xlim()
        ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if lo <= t <= hi]
        ax.set_xticks(ticks, labels=[str(t) for t in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[1].legend(fontsize=7, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    n_seeds = len(select("stable", "full_share"))
    fig.suptitle(
        f"Slot identity ablation ({n_seeds} seeds, {_talk_note(rows[0]['cfg'])}): "
        "moving (dashed) vs stable (solid)"
    )
    return fig


def plot_agent_sweep(rows):
    """Final RMSE, AUC, and final NLPD vs. number of robots, one line per policy.

    Error bars are 95% confidence intervals of the mean across seeds.
    """
    from src.mission_sweep import mean_ci  # local import: avoids a cycle

    # ALC_path is drawn last and thicker: it overlaps full_share and the oracle
    order = [p for p in POLICY_STYLES if p != "k_sites_ALC_path"] + ["k_sites_ALC_path"]
    styles = {p: dict(POLICY_STYLES[p]) for p in order}
    styles["k_sites_ALC_path"].update(lw=2.2, zorder=3)
    metrics = {
        "final RMSE": lambda r: r["rmse"][-1],
        "AUC (mean RMSE over the mission)": lambda r: np.mean(r["rmse"]),
        "final NLPD": lambda r: r["nlpd"][-1],
    }
    ms = sorted({r["cfg"]["n_robots"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, (ylabel, metric) in zip(axes, metrics.items()):
        for policy, style in styles.items():
            points = []
            for m in ms:
                rs = [
                    r
                    for r in rows
                    if r["cfg"]["policy"] == policy and r["cfg"]["n_robots"] == m
                ]
                if rs:
                    points.append((m, *mean_ci([metric(r) for r in rs])))
            if not points:
                continue
            x, y, ci = np.array(points).T
            ax.errorbar(x, y, yerr=ci, marker="o", capsize=3, label=policy, **style)
        ax.set(xlabel="number of robots", ylabel=ylabel, xticks=ms)
    axes[0].legend(fontsize=7)
    c = rows[0]["cfg"]
    n_seeds = len({r["cfg"]["seed"] for r in rows})
    fig.suptitle(
        f"Team size ({n_seeds} seeds, k = {c['k']}, {c['slots']} slots, "
        f"{c['steps']} steps per robot, {_talk_note(c)})"
    )
    return fig


def _all_trails(ax, paths, t, lw=0.8):
    """Draw every robot's path up to step t on ax (colored by robot)."""
    for i in range(paths.shape[1]):
        ax.plot(paths[: t + 1, i, 0], paths[: t + 1, i, 1], color=f"C{i}", lw=lw)


def animate_mission(result, fps=8):
    """Animation of a recorded mission (run(cfg, record=True)), one frame per step.

    Left column: true field with every robot's path so far, and team RMSE so far.
    Then one column per robot: its fused mean (top) with the sites it holds as
    crosses colored by sender, and its fused variance (bottom) with every
    robot's current position. Save with anim.save(path, writer=PillowWriter(fps)).
    """
    from matplotlib.animation import FuncAnimation

    cfg, paths = result["cfg"], result["paths"]
    maps, held, rmse = result["maps"], result["held_sites"], result["rmse"]
    M, n, T = cfg.n_robots, cfg.test_grid, cfg.steps
    truth = result["field"].value(grid(n))
    lo, hi = truth.min(), truth.max()
    img = dict(origin="lower", extent=(0, 1, 0, 1))

    fig, axes = plt.subplots(
        2, M + 1, figsize=(3.4 * (M + 1), 6.2), layout="constrained", squeeze=False
    )
    ax = axes[0, 0]
    ax.imshow(truth.reshape(n, n), cmap="viridis", vmin=lo, vmax=hi, **img)
    ax.set_title("true field + paths", fontsize=9)
    trails = [ax.plot([], [], color=f"C{i}", lw=1.2)[0] for i in range(M)]
    heads = [ax.plot([], [], "o", color=f"C{i}", mec="k", ms=5)[0] for i in range(M)]

    ax = axes[1, 0]
    (err_line,) = ax.plot([], [], color="k")
    ax.set(xlim=(0, T), ylim=(0, 1.05 * rmse.max()), xlabel="step", ylabel="team RMSE")
    ax.set_title("team RMSE", fontsize=9)

    mean_ims, var_ims, site_marks, var_heads = [], [], [], []
    for j in range(M):
        ax = axes[0, j + 1]
        mean_ims.append(
            ax.imshow(
                maps[0, j, 0].reshape(n, n), cmap="viridis", vmin=lo, vmax=hi, **img
            )
        )
        ax.set_title(f"robot {j} fused mean", fontsize=9)
        site_marks.append(
            {
                s: ax.plot([], [], "x", color=f"C{s}", ms=4, mew=1.2)[0]
                for s in range(M)
                if s != j
            }
        )
        ax = axes[1, j + 1]
        var_ims.append(
            ax.imshow(
                maps[0, j, 1].reshape(n, n), cmap="magma", vmin=0.0, vmax=1.0, **img
            )
        )
        ax.set_title(f"robot {j} fused variance", fontsize=9)
        var_heads.append(
            [ax.plot([], [], "o", color=f"C{i}", mec="w", ms=4)[0] for i in range(M)]
        )
    for ax in axes.flat:
        ax.tick_params(labelsize=7)
    fig.colorbar(mean_ims[0], ax=axes[0, :], shrink=0.8, label="field value")
    fig.colorbar(var_ims[0], ax=axes[1, :], shrink=0.8, label="variance")
    title = fig.suptitle("")

    def draw(t):
        for i in range(M):
            trails[i].set_data(paths[: t + 1, i, 0], paths[: t + 1, i, 1])
            heads[i].set_data([paths[t, i, 0]], [paths[t, i, 1]])
        err_line.set_data(np.arange(t + 1), rmse[: t + 1])
        for j in range(M):
            mean_ims[j].set_data(maps[t, j, 0].reshape(n, n))
            var_ims[j].set_data(maps[t, j, 1].reshape(n, n))
            X, senders = held[t][j]
            for s, mark in site_marks[j].items():
                mark.set_data(X[senders == s, 0], X[senders == s, 1])
            for i in range(M):
                var_heads[j][i].set_data([paths[t, i, 0]], [paths[t, i, 1]])
        title.set_text(
            f"{cfg.policy}  (k = {cfg.k}, {cfg.slots} slots, seed {cfg.seed}, "
            f"{_talk_note(cfg)})   "
            f"step {t + 1}/{T}   team RMSE {rmse[t]:.3f}"
        )

    return FuncAnimation(fig, draw, frames=T, interval=1000 / fps)


def plot_filmstrip(results, quantity="var", robot=0, steps=None):
    """One robot's fused mean or variance at a few steps, one row per mission.

    results come from run(cfg, record=True), typically one per policy on the
    same seed (so the true field is the same in every row). Every robot's path
    so far is drawn on each panel, so you can see whether `robot` knows about
    the places its teammates have been. quantity is "mean" or "var"; for
    "mean" the true field is added as the last column.
    """
    cfg0 = results[0]["cfg"]
    T, n = cfg0.steps, cfg0.test_grid
    if steps is None:
        steps = (T // 6, T // 3, 2 * T // 3, T)
    q = 0 if quantity == "mean" else 1
    truth = results[0]["field"].value(grid(n))
    lo, hi = truth.min(), truth.max()
    cols = len(steps) + (quantity == "mean")
    fig, axes = plt.subplots(
        len(results),
        cols,
        figsize=(2.2 * cols + 1.0, 2.2 * len(results)),
        layout="constrained",
        squeeze=False,
    )
    style = (
        dict(cmap="viridis", vmin=lo, vmax=hi)
        if quantity == "mean"
        else dict(cmap="magma", vmin=0.0, vmax=1.0)
    )
    img = dict(origin="lower", extent=(0, 1, 0, 1))
    for row, res in enumerate(results):
        for col, s in enumerate(steps):
            ax = axes[row, col]
            im = ax.imshow(res["maps"][s - 1, robot, q].reshape(n, n), **style, **img)
            _all_trails(ax, res["paths"], s - 1)
            if row == 0:
                ax.set_title(f"step {s}", fontsize=9)
        if quantity == "mean":
            ax = axes[row, -1]
            ax.imshow(truth.reshape(n, n), **style, **img)
            _all_trails(ax, res["paths"], T - 1)
            if row == 0:
                ax.set_title("true field", fontsize=9)
        axes[row, 0].set_ylabel(res["cfg"].policy, fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.5, label="field value" if q == 0 else "variance")
    name = "mean" if q == 0 else "variance"
    fig.suptitle(
        f"robot {robot}'s fused {name} over time "
        f"(k = {cfg0.k}, {cfg0.slots} slots, seed {cfg0.seed}, {_talk_note(cfg0)}); "
        "lines = all robots' paths"
    )
    return fig


def plot_slot_updates(results):
    """Which slots the receivers update at every step, one row per policy.

    results come from run(cfg, record=True), one per policy with the same
    cfg otherwise. Column i is sender robot i: a dot at (step t, slot a) means
    robot i sent slot a at step t, so every other robot replaced its site
    (i, a) (full mesh, so all receivers update the same slots). Hollow dots
    fill a slot for the first time, filled dots overwrite a site the receivers
    already held. Grey marks slots that do not exist yet. With moving slots a
    filled dot replaces a site somewhere else (see sim.summary_points).
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    cfg0 = results[0]["cfg"]
    M, T = cfg0.n_robots, cfg0.steps
    steps = np.arange(T)
    # How many summary points (slots) each robot has after step t (one reading per step)
    n_slots = (
        steps + 1 if cfg0.slots == "stable" else np.minimum(steps + 1, cfg0.n_inducing)
    )
    top = n_slots[-1] - 0.5
    fig, axes = plt.subplots(
        len(results),
        M,
        figsize=(3.6 * M + 0.6, 1.9 * len(results) + 1.0),
        layout="constrained",
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for row, res in enumerate(results):
        for i in range(M):
            ax = axes[row, i]
            ax.fill_between(steps, n_slots - 0.5, top, step="mid", color="0.9", lw=0)
            seen, new, old = set(), [], []
            for t, sent in enumerate(res["sent_slots"]):
                for a in map(int, sent[i]):
                    (old if a in seen else new).append((t, a))
                    seen.add(a)
            for pts, face in ((new, "none"), (old, f"C{i}")):
                if pts:
                    t, a = np.array(pts).T
                    ax.scatter(t, a, s=7, facecolors=face, edgecolors=f"C{i}", lw=0.6)
            note = (
                f"{len(new)} new, {len(old)} replaced"
                if new
                else "header only, no sites"
            )
            ax.text(
                0.02,
                0.95,
                note,
                transform=ax.transAxes,
                va="top",
                fontsize=7,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5),
            )
            ax.tick_params(labelsize=7)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            if row == 0:
                ax.set_title(
                    f"slots of robot {i}, as updated by the others", fontsize=9
                )
        axes[row, 0].set_ylabel(f"{res['cfg'].policy}\nslot", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("step", fontsize=8)
    axes[0, 0].set(xlim=(-1, T), ylim=(-1, top))
    marks = dict(marker="o", ls="", ms=4, mec="0.3", mew=0.8)
    handles = [
        Line2D([], [], mfc="none", label="first site in that slot", **marks),
        Line2D([], [], mfc="0.3", label="replaces a site the receivers held", **marks),
        Patch(color="0.9", label="slot does not exist yet"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=8)
    fig.suptitle(
        f"Slots updated at receivers each step (k = {cfg0.k}, {cfg0.slots} slots, "
        f"seed {cfg0.seed}, {M} robots, full mesh, {_talk_note(cfg0)})"
    )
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
