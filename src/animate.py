"""Fused mean and variance over time, for every policy on the same seed.

Run from repo root via `python -m src.animate`
Writes to figures/ (git-ignored):
- anim_<policy>.gif: one frame per step (see plots.animate_mission)
- filmstrip_mean.png, filmstrip_var.png: robot 0's fused mean / variance at a
  few steps, one row per policy (a static version for the report)
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render off-screen (also inside worker processes)

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from tqdm import tqdm

from src.plots import animate_mission, plot_filmstrip
from src.policies import POLICIES
from src.sim import SimConfig, run

SEED = 0
K = 3
FPS = 8


def record_and_animate(policy):
    """Run one recorded mission, save its GIF, and return the result for filmstrips."""
    r = run(SimConfig(policy=policy, k=K, seed=SEED), record=True)
    anim = animate_mission(r, fps=FPS)
    anim.save(f"figures/anim_{policy}.gif", writer=PillowWriter(fps=FPS), dpi=80)
    plt.close("all")
    return r


if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool:
        results = list(
            tqdm(
                pool.map(record_and_animate, POLICIES), total=len(POLICIES), desc="GIFs"
            )
        )
    # bbox_inches="tight" keeps the long policy names on the left from being clipped
    for quantity in ("mean", "var"):
        plot_filmstrip(results, quantity).savefig(
            f"figures/filmstrip_{quantity}.png", dpi=150, bbox_inches="tight"
        )
    print("wrote figures/anim_<policy>.gif, filmstrip_mean.png, filmstrip_var.png")
