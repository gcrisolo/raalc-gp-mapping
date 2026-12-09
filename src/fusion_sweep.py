"""Likelihood sites vs. naive fusion paired over seeds.

Run from repo root via `python -m src.fusion_sweep`
- "sites": robots send deflated likelihood sites (posterior / prior), our method
- "naive": robots send their posterior mean and variance as if they were readings,
  so receivers count the prior (and data near each site) more than once
Writes results/fusion_sweep.json and prints a paired table (final RMSE, final NLPD).
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats
from tqdm import tqdm

from src.mission_sweep import summarize
from src.sim import SimConfig

FUSIONS = ("sites", "naive")
CASES = [("k_sites_ALC_path", k) for k in (1, 3, 5)] + [
    ("full_share", 3)
]  # (policy, k)


def configs(seeds=range(10)):
    """Every (fusion, policy, k, seed) mission; other settings are SimConfig defaults."""
    return [
        SimConfig(policy=p, k=k, fusion=f, seed=s)
        for f in FUSIONS
        for p, k in CASES
        for s in seeds
    ]


def print_table(rows):
    """naive -> sites means; wins = seeds where sites is lower; p = Wilcoxon signed-rank."""
    by = {
        (r["cfg"]["fusion"], r["cfg"]["policy"], r["cfg"]["k"], r["cfg"]["seed"]): r
        for r in rows
    }
    seeds = sorted({r["cfg"]["seed"] for r in rows})
    metrics = {
        "final RMSE": lambda r: r["rmse"][-1],
        "final NLPD": lambda r: r["nlpd"][-1],
    }
    print(f"\nNaive vs. site fusion, paired over {len(seeds)} seeds")
    print(
        f"{'policy':18} {'k':>2} "
        + " ".join(f"{m + ' naive -> sites (wins, p)':>40}" for m in metrics)
    )
    for p, k in CASES:
        cells = []
        for metric in metrics.values():
            nv = np.array([metric(by[("naive", p, k, s)]) for s in seeds])
            st = np.array([metric(by[("sites", p, k, s)]) for s in seeds])
            pv = stats.wilcoxon(st, nv).pvalue
            cells.append(
                f"{nv.mean():7.3f} -> {st.mean():7.3f} ({(st < nv).sum():2d}/{len(seeds)}, {pv:.3f})"
            )
        print(f"{p:18} {k:>2} " + " ".join(f"{c:>40}" for c in cells))


# Run from root dir via `python -m src.fusion_sweep`
if __name__ == "__main__":
    cfgs = configs()
    with ProcessPoolExecutor() as pool:
        rows = list(tqdm(pool.map(summarize, cfgs), total=len(cfgs), desc="missions"))
    Path("results").mkdir(exist_ok=True)
    Path("results/fusion_sweep.json").write_text(json.dumps(rows))
    print_table(rows)
