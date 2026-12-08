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

Rate-distortion mission sweep (10 seeds x all policies):
```bash
python -m src.mission_sweep
```
Writes `results/sweep.json`, prints a summary table, and saves `figures/rate_distortion.png` (map error vs. bytes per robot per round).

## Code structure
| File | Purpose |
| --- | --- |
| `fields.py` | Ground-truth field (GP sample via random Fourier features) and `grid(n)` |
| `gp.py` | SE kernel and `ExactGP` (fixed hyperparameters); also the oracle |
| `planner.py` | Voronoi cells, highest-variance goal, straight-line step |
| `comms.py` | `Packet` and byte sizes (11 B header, 17 B per site) |
| `sites.py` | `deflate` (posterior → site), `condition_on_sites` (fusion), `make_sites` |
| `policies.py` | Which sites each policy sends: one `select` function per policy, the `POLICIES` table, greedy ALC |
| `sim.py` | `SimConfig` and `run`: sense → share → fuse → score → plan |
| `plots.py` | All figures; `python -m src.plots` runs the demos |
| `mission_sweep.py` | Runs every policy/k/seed combo in parallel; summary table and rate-distortion data |
