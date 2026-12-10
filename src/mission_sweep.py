"""Run mission configs over changing policy/k/seed/slot mode in parallel and summarize them.

Run from repo root via `python -m src.mission_sweep`
- outputs go in results/sweep.json (and printed tables)
- If python command does not work, ensure you ran `pixi shell` before
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy import stats
from tqdm import tqdm

from src.plots import plot_rate_distortion, plot_slot_ablation
from src.sim import SLOT_MODES, SimConfig, run

FIXED_POLICIES = (
    "position_only",
    "full_share",
    "centralized_oracle",
)  # these policies don't use k
K_POLICIES = (
    "k_sites_random",
    "k_sites_ALC_prior",
    "k_sites_ALC_path",
    "k_sites_evenly_spaced",
    "k_sites_recent_window",
    "k_sites_most_recent",
)  # but these do!


def configs(seeds=range(10), ks=(1, 2, 3, 5, 10, 20, 30), slot_modes=SLOT_MODES):
    """Return all mission configs for a sweep.

    seed changes field, start position, and noise. Slot mode only changes which
    sites exist, so position_only and centralized_oracle give the same result in
    both modes (they are run in both anyway so every mode has a full set)."""
    cfgs = []
    for slots in slot_modes:
        for seed in seeds:
            cfgs += [
                SimConfig(policy=p, seed=seed, slots=slots) for p in FIXED_POLICIES
            ]
            cfgs += [
                SimConfig(policy=p, k=k, seed=seed, slots=slots)
                for p in K_POLICIES
                for k in ks
            ]
    return cfgs


def summarize(cfg):
    """Runs a mission and returns summary numbers (good to plot) in a dict"""
    r = run(cfg)
    return {
        "cfg": asdict(cfg),
        "rmse": r["rmse"].tolist(),
        "nlpd": r["nlpd"].tolist(),
        "rmse_pooled": r["rmse_pooled"].tolist(),
        "bytes_per_robot": float(r["payload_bytes"].mean() / cfg.n_robots),
    }


def mean_ci(x):
    """Mean, 95% confidence half-width (for normal approx.)"""
    x = np.asarray(x, dtype=float)
    # xbar +- 1.96*(sigma/sqrt(n)) = 95% confidence interval,
    # where +-1.96 is how many standard deviations to capture 95%
    # of a normal distribution
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def group_key(cfg):
    """(slots, policy, k) with k = None for policies that ignore k."""
    return (
        cfg["slots"],
        cfg["policy"],
        cfg["k"] if cfg["policy"] in K_POLICIES else None,
    )


def print_table(rows):
    """rows (slots, policy, k) -> payload, final RMSE, AUC (mean RMSE over the mission), final NLPD"""
    groups = {}
    for r in rows:
        # looks up key, inserts empty list if key not there,
        # and finally appends r to the list
        groups.setdefault(group_key(r["cfg"]), []).append(r)

    print(
        f"{'slots':6} {'policy':20} {'k':>2} {'B/robot/step':>13} "
        f"{'final RMSE':>16} {'AUC':>16} {'final NLPD':>17}"
    )
    for (slots, policy, k), rs in groups.items():
        final = mean_ci([r["rmse"][-1] for r in rs])
        auc = mean_ci([np.mean(r["rmse"]) for r in rs])
        nlpd = mean_ci([r["nlpd"][-1] for r in rs])
        b = np.mean([r["bytes_per_robot"] for r in rs])
        k_str = "-" if k is None else str(k)
        print(
            f"{slots:6} {policy:20} {k_str:>2} {b:13.0f} "
            f"{final[0]:9.3f} ± {final[1]:.3f} {auc[0]:9.3f} ± {auc[1]:.3f} "
            f"{nlpd[0]:9.3f} ± {nlpd[1]:.3f}"
        )


def print_slot_comparison(rows):
    """Paired (same seed) stable vs moving slots for every policy that sends sites.

    wins = seeds where stable has the lower value; p is a two-sided Wilcoxon
    signed-rank test on the per-seed pairs.
    """
    by_key = {(*group_key(r["cfg"]), r["cfg"]["seed"]): r for r in rows}
    metrics = {
        "final RMSE": lambda r: r["rmse"][-1],
        "AUC": lambda r: np.mean(r["rmse"]),
        "final NLPD": lambda r: r["nlpd"][-1],
    }
    seeds = sorted({r["cfg"]["seed"] for r in rows})
    pairs = [(p, k) for p in K_POLICIES for k in sorted({r["cfg"]["k"] for r in rows})]
    pairs.append(("full_share", None))

    print(f"\nStable vs moving slots, paired over {len(seeds)} seeds")
    print(
        f"{'policy':20} {'k':>2} "
        + " ".join(f"{name + ' mov -> stb (wins, p)':>36}" for name in metrics)
    )
    for policy, k in pairs:
        if (("stable", policy, k, seeds[0]) not in by_key) or (
            ("moving", policy, k, seeds[0]) not in by_key
        ):
            continue
        cells = []
        for metric in metrics.values():
            mov = np.array([metric(by_key[("moving", policy, k, s)]) for s in seeds])
            stb = np.array([metric(by_key[("stable", policy, k, s)]) for s in seeds])
            p = stats.wilcoxon(stb, mov).pvalue
            cells.append(
                f"{mov.mean():6.3f} -> {stb.mean():6.3f} "
                f"({(stb < mov).sum():2d}/{len(seeds)}, {p:.3f})"
            )
        k_str = "-" if k is None else str(k)
        print(f"{policy:20} {k_str:>2} " + " ".join(f"{c:>36}" for c in cells))


def print_policy_comparison(rows, slots):
    """Seed-paired ALC_path vs random, ALC_path vs ALC_prior at every k.

    One method/seed outperforms another method on the same seed if it has lower final RMSE.
    %'s represent mean improvement
    p is a two-sided Wilcoxon signed-rank test on the seed pairs.
    """
    by_key = {(*group_key(r["cfg"]), r["cfg"]["seed"]): r for r in rows}
    seeds = sorted({r["cfg"]["seed"] for r in rows})
    ks = sorted({r["cfg"]["k"] for r in rows if r["cfg"]["policy"] in K_POLICIES})

    def final(policy, k):
        return np.array([by_key[(slots, policy, k, s)]["rmse"][-1] for s in seeds])

    print(
        f"\nALC_path vs baselines, final RMSE, {slots} slots, paired over {len(seeds)} seeds"
    )
    for k in ks:
        a = final("k_sites_ALC_path", k)
        cells = []
        for other in ("k_sites_random", "k_sites_ALC_prior"):
            b = final(other, k)
            p = stats.wilcoxon(a, b).pvalue
            cells.append(
                f"vs {other}: {(a < b).sum():2d}/{len(seeds)} wins, "
                f"{np.mean(b - a) / np.mean(b):+.1%}, p={p:.3f}"
            )
        print(f"k={k}: " + " | ".join(cells))


# Run from root dir via `python -m src.mission_sweep`
# (make sure you did 'pixi shell' beforehand!)
if __name__ == "__main__":
    cfgs = configs()
    t0 = time.time()
    with ProcessPoolExecutor() as pool:
        rows = list(tqdm(pool.map(summarize, cfgs), total=len(cfgs), desc="missions"))
    Path("results").mkdir(exist_ok=True)
    out = Path("results/sweep.json")
    out.write_text(json.dumps(rows))
    Path("figures").mkdir(exist_ok=True)
    default = SimConfig().slots
    plot_rate_distortion(rows, slots=default).savefig(
        "figures/rate_distortion.png", dpi=150
    )
    plot_slot_ablation(rows).savefig("figures/slot_ablation.png", dpi=150)
    print(f"Ran {len(rows)} missions in {time.time() - t0:.0f} s -> {out}")
    print(f"figures/rate_distortion.png uses the default slot mode ({default!r})")
    print_table(rows)
    print_slot_comparison(rows)
    print_policy_comparison(rows, default)
