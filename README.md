# RAALC: Receiver-Aware active learning Cohn
> Code by Gavin Crisologo and CJ Nygard for Dr. Nirupam Roy's CMSC818V class.

Decentralized multi-robot gaussian process (GP) mapping (restricted under a per-packet byte budget).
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
- `figures/rate_distortion.png`: map error vs. bytes per robot per step (default slot mode)
- `figures/slot_ablation.png`: final RMSE and NLPD vs. bytes, moving vs. stable slots

Team-size sweep (2, 3, 4, 6, 8 robots x all policies at k = 3, 10 seeds):
```bash
python -m src.agent_sweep
```
Writes `results/agent_sweep.json`, prints per-team-size tables and paired tests, and saves `figures/agent_sweep.png`.

Fused maps over time (every policy, seed 0, k = 3):
```bash
python -m src.animate
```
Writes `figures/anim_<policy>.gif` (one frame per step: paths, team RMSE, each robot's fused mean
with the sites it holds, and its fused variance) and `figures/filmstrip_mean.png` /
`figures/filmstrip_var.png` (robot 0's map at a few steps, one row per policy).

Slot updates over time (every policy, seed 0, k = 3, both slot modes):
```bash
python -m src.slot_updates
```
Writes `figures/slot_updates_stable.png` and `figures/slot_updates_moving.png`: one row per policy,
one column per sender, and a dot at (step, slot) when the sender sent that slot, so every receiver
replaced its site there. Hollow dots fill a slot for the first time; filled dots overwrite one.

## Rate limit
Robots only talk every `SimConfig.comm_every` steps (default 10): at the end of steps 10, 20, ...,
every robot broadcasts one packet (header + its policy's sites) to every other robot. On the other
steps nothing is sent, not even the header, so each robot plans its Voronoi cell from the last
position it heard from each teammate. `comm_every = 1` is the original talk-every-step setup.
`centralized_oracle` is the no-limits bound and ignores the rate limit. Bytes are reported per
robot per step, with silent steps counted as 0.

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
| `agent_sweep.py` | Every policy at k = 3 for several team sizes; tables, paired tests, and figure |
| `animate.py` | Records one mission per policy; GIFs and filmstrips of the fused mean and variance |
| `slot_updates.py` | Records one mission per policy and slot mode; which slots receivers update each step |
