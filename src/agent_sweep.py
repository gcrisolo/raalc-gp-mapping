"""How team size changes results: every policy at k = 3 for several robot counts.

Run from repo root via `python -m src.agent_sweep`
- outputs go in results/agent_sweep.json, figures/agent_sweep.png, and printed tables

Each robot still flies cfg.steps steps, so a bigger team takes more readings in
total. Payload per robot per broadcast is unchanged (k sites), but each broadcast
reaches more neighbors, and ALC_path sums its gain over all of them.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats
from tqdm import tqdm

from src.mission_sweep import mean_ci, summarize
from src.plots import plot_agent_sweep
from src.sim import SimConfig

N_ROBOTS = (2, 3, 4, 6, 8)
POLICY_ORDER = (
    "position_only",
    "k_sites_random",
    "k_sites_ALC_prior",
    "k_sites_ALC_path",
    "full_share",
    "centralized_oracle",
)


def configs(seeds=range(10), n_robots=N_ROBOTS, k=3):
    """All missions for the sweep (the default slot mode from SimConfig)."""
    return [
        SimConfig(policy=p, k=k, n_robots=m, seed=s)
        for m in n_robots
        for s in seeds
        for p in POLICY_ORDER
    ]


def print_tables(rows):
    """Per team size: each policy's final RMSE, NLPD, and share of the gap closed,
    then paired tests of ALC_path against random and ALC_prior.

    gap closed = (position_only - policy) / (position_only - policy's same-paths bound)
    on final RMSE (0 = no better than sharing nothing, 1 = lost nothing to the byte budget).
    """
    by = {(r["cfg"]["n_robots"], r["cfg"]["policy"], r["cfg"]["seed"]): r for r in rows}
    ms = sorted({r["cfg"]["n_robots"] for r in rows})
    seeds = sorted({r["cfg"]["seed"] for r in rows})

    def final(m, p, metric="rmse"):
        return np.array([by[(m, p, s)][metric][-1] for s in seeds])

    print(
        f"{'M':>2} {'policy':20} {'final RMSE':>16} {'final NLPD':>16} {'gap closed':>10}"
    )
    for m in ms:
        none = final(m, "position_only").mean()
        # best = final(m, "centralized_oracle").mean()
        for p in POLICY_ORDER:
            rm, rci = mean_ci(final(m, p))
            nm, nci = mean_ci(final(m, p, "nlpd"))
            # Previously was (none - best), but best was from oracle RMSE (which flies diff. path)
            # Changed to (none - bound) (to be w.r.t policy's own same-paths bound)
            bound = np.mean([by[(m, p, s)]["rmse_pooled"][-1] for s in seeds])
            gap = (none - rm) / (none - bound)
            print(
                f"{m:2d} {p:20} {rm:9.3f} ± {rci:.3f} {nm:9.3f} ± {nci:.3f} {gap:10.0%}"
            )
        print()

    print(
        "ALC_path vs baselines on final RMSE (wins = seeds where ALC_path is lower; Wilcoxon p)"
    )
    for m in ms:
        a = final(m, "k_sites_ALC_path")
        cells = []
        for other in ("k_sites_random", "k_sites_ALC_prior"):
            b = final(m, other)
            cells.append(
                f"vs {other}: {(a < b).sum():2d}/{len(seeds)} wins, "
                f"{np.mean(b - a) / np.mean(b):+.1%}, p={stats.wilcoxon(a, b).pvalue:.3f}"
            )
        print(f"M={m}: " + " | ".join(cells))


# Run from root dir via `python -m src.agent_sweep`
if __name__ == "__main__":
    cfgs = configs()
    t0 = time.time()
    with ProcessPoolExecutor() as pool:
        rows = list(tqdm(pool.map(summarize, cfgs), total=len(cfgs), desc="missions"))
    Path("results").mkdir(exist_ok=True)
    out = Path("results/agent_sweep.json")
    out.write_text(json.dumps(rows))
    Path("figures").mkdir(exist_ok=True)
    plot_agent_sweep(rows).savefig("figures/agent_sweep.png", dpi=150)
    print(f"Ran {len(rows)} missions in {time.time() - t0:.0f} s -> {out}")
    print_tables(rows)
