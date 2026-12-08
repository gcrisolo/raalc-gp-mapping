"""Run mission configs over changing policy/k/seed in parallel and summarize them.

Run from repo root via `python -m src.mission_sweep`
- outputs go in results/sweep.json (and a printed table)
- If python command does not work, ensure you ran `pixi shell` before
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.plots import plot_rate_distortion
from src.sim import SimConfig, run

FIXED_POLICIES = (
    "position_only",
    "full_share",
    "centralized_oracle",
)  # these policies don't use k
K_POLICIES = (
    "k_sites_random",
    "k_sites_ALC_prior",
    "k_sites_ALC_path",
)  # but these do!


def configs(seeds=range(10), ks=(1, 2, 3, 5)):
    """Return all mission configs for a sweep.

    seed changes field, start position, and noise"""
    cfgs = []
    for seed in seeds:
        cfgs += [SimConfig(policy=p, seed=seed) for p in FIXED_POLICIES]
        cfgs += [SimConfig(policy=p, k=k, seed=seed) for p in K_POLICIES for k in ks]
    return cfgs


def summarize(cfg):
    """Runs a mission and returns summary numbers (good to plot) in a dict"""
    r = run(cfg)
    return {
        "cfg": asdict(cfg),
        "rmse": r["rmse"].tolist(),
        "bytes_per_robot": float(r["payload_bytes"].mean() / cfg.n_robots),
    }


def mean_ci(x):
    """Mean, 95% confidence half-width (for normal approx.)"""
    x = np.asarray(x, dtype=float)
    # xbar +- 1.96*(sigma/sqrt(n)) = 95% confidence interval,
    # where +-1.96 is how many standard deviations to capture 95%
    # of a normal distribution
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def print_table(rows):
    """rows (policy, k) -> payload, final RMSE, AUC (mean RMSE over the mission)"""
    groups = {}
    for r in rows:
        c = r["cfg"]
        key = (c["policy"], c["k"] if c["policy"] in K_POLICIES else None)
        # looks up key, inserts empty list if key not there,
        # and finally appends r to the list
        groups.setdefault(key, []).append(r)

    print(
        f"{'policy':20} {'k':>2} {'B/robot/round':>13} {'final RMSE':>16} {'AUC':>16}"
    )
    for (policy, k), rs in groups.items():
        final = mean_ci([r["rmse"][-1] for r in rs])
        auc = mean_ci([np.mean(r["rmse"]) for r in rs])
        b = np.mean([r["bytes_per_robot"] for r in rs])
        k_str = "-" if k is None else str(k)
        print(
            f"{policy:20} {k_str:>2} {b:13.0f} "
            f"{final[0]:9.3f} ± {final[1]:.3f} {auc[0]:9.3f} ± {auc[1]:.3f}"
        )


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
    plot_rate_distortion(rows).savefig("figures/rate_distortion.png", dpi=150)
    print(f"Ran {len(rows)} missions in {time.time() - t0:.0f} s -> {out}")
    print_table(rows)
