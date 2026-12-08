"""Which slots the receivers update at every step, for every policy.

Run from repo root via `python -m src.slot_updates`
Writes figures/slot_updates_<slots>.png for both slot modes (seed 0, k = 3):
one row per policy, one column per sender (see plots.plot_slot_updates).
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render off-screen

from tqdm import tqdm  # noqa: E402

from src.plots import plot_slot_updates  # noqa: E402
from src.policies import POLICIES  # noqa: E402
from src.sim import SLOT_MODES, SimConfig, run  # noqa: E402

SEED = 0
K = 3


def record_slots(job):
    """Run one recorded mission and keep only what the plot needs (the maps are large)."""
    policy, slots = job
    r = run(SimConfig(policy=policy, slots=slots, k=K, seed=SEED), record=True)
    return {"cfg": r["cfg"], "sent_slots": r["sent_slots"]}


if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    jobs = list(product(POLICIES, SLOT_MODES))
    with ProcessPoolExecutor() as pool:
        results = list(tqdm(pool.map(record_slots, jobs), total=len(jobs), desc="missions"))
    for slots in SLOT_MODES:
        rows = [r for r in results if r["cfg"].slots == slots]  # POLICIES order
        plot_slot_updates(rows).savefig(
            f"figures/slot_updates_{slots}.png", dpi=150, bbox_inches="tight"
        )
    print("wrote figures/slot_updates_<slots>.png")
