# cmsc818v-gp-project

Decentralized multi-robot GP mapping (restricted under a per-packet byte budget).
Each robot fits a GP to its own readings and shares likelihood sites 
(posterior / prior) so that receivers can fuse them without double counting.

## Setup 
```bash
pixi install # creates .pixi/ with Python 3.12, numpy, scipy, matplotlib, pytest  
pixi shell # Activate the pixi environment
```

## Run  
> From the repo root, inside `pixi shell`:

Plots
```bash
python -m src.plots
```
Writes to `figures/` (git-ignored):
- `field.png`: the synthetic field at three lengthscales
- `gp_path.png`: one exact GP learning from a handmade path 
- `mission_<policy>.png`: paths, fused maps, and received sites for each policy in `POLICIES`
- `rmse_compare.png`: team RMSE over time for those policies

Rate-distortion mission sweep (10 seeds x all policies x both slot modes):
```bash
python -m src.mission_sweep
```
Writes `results/sweep.json`, prints a summary table (final RMSE, AUC, final NLPD) and a paired
stable-vs-moving slot comparison, and saves:
- `figures/rate_distortion.png`: map error vs. bytes per robot per round (default slot mode)
- `figures/slot_ablation.png`: final RMSE and NLPD vs. bytes, moving vs. stable slots

## Slots
A site's slot id says which of the sender's summary points it describes; a receiver keeps one
site per (sender, slot) and a newer one replaces the older. `SimConfig.slots` picks the summary points:
- `"stable"` (default): every reading is a summary point and slot j is reading j forever, so a
  re-sent slot refreshes a site at the same place.
- `"moving"` (the original): up to `n_inducing` readings evenly spaced along the path. Slots drift
  as the path grows, so a newer site overwrites an older one somewhere else and that information is lost.

Scores: team RMSE of each robot's fused mean on a 50 x 50 grid, and NLPD (negative log predictive
density of a fresh noisy reading, which also checks that the variance is honest; see `sim.expected_nlpd`).

## Code structure
| File | Purpose |
| --- | --- |
| `fields.py` | Ground-truth field (GP sample via random Fourier features) and `grid(n)` |
| `gp.py` | SE kernel and `ExactGP` (fixed hyperparameters); also the oracle |
| `planner.py` | Voronoi cells, highest-variance goal, straight-line step |
| `comms.py` | `Packet` and byte sizes (11 B header, 17 B per site) |
| `sites.py` | `deflate` (posterior → site), `condition_on_sites` (fusion), `make_sites` |
| `policies.py` | Which sites each policy sends: one `select` function per policy, the `POLICIES` table, greedy ALC |
| `sim.py` | `SimConfig` and `run`: sense → share → fuse → score (RMSE, NLPD) → plan; summary points (slots) |
| `plots.py` | All figures; `python -m src.plots` runs the demos |
| `mission_sweep.py` | Runs every policy/k/seed/slot-mode combo in parallel; summary table and rate-distortion data |
