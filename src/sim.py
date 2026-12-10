"""Mission loop where robots sense, share packets, fuse what they receive, and plan"""

from dataclasses import dataclass

import numpy as np

from src.comms import HEADER_BYTES, Packet
from src.fields import GPSampleField, grid
from src.gp import ExactGP
from src.planner import choose_goal, step_towards, voronoi_labels
from src.policies import POLICIES, SenderView
from src.sites import condition_on_sites, make_sites


@dataclass
class SimConfig:
    policy: str = "position_only"  # one of POLICIES
    n_robots: int = 3
    slots: str = "stable"  # "stable", "moving", or "grid" (see summary_points)
    n_inducing: int = 20  # P: summary points per robot ("moving" slots only)
    grid_side: int = 10  # "grid" slots: a fixed grid_side x grid_side grid
    k: int = 3  # num of sites per packet for k-limited policies (17 bytes per site)
    # Rate limit: robots only talk at the end of steps x, 2x, 3x, ... (1 = every step).
    # On the other steps nothing is sent, not even the header.
    comm_every: int = 10
    steps: int = 60  # Reduced from 150 -> 60 to add time pressure (increase difficulty)
    step_len: float = 0.04  # max dist. a robot moves per step (travel budget B)
    noise_std: float = 0.05  # sensor noise standard deviation
    lengthscale: float = 0.08  # used for true field and robots' GPs (fixed theta)
    # reduced from 0.15 -> 0.08 to increase field difficulty
    test_grid: int = 50  # 50 x 50 points for RMSE
    plan_grid: int = 25  # 25 x 25 candidate goals for the planner
    seed: int = 0
    # "sites": send deflated likelihood sites (our version)
    # "naive": send posterior mean/var as if they were readings (counts prior twice)
    fusion: str = "sites"


SLOT_MODES = ("moving", "stable")  # the on-path modes mission_sweep compares
# "grid" puts sites off the path (used by fusion_sweep), see summary_points
ALL_SLOT_MODES = SLOT_MODES + ("grid",)


def summary_points(gp, P, slots="moving", grid_side=10):
    """Candidate site locations in slot order (row j is slot j).

    Stand-in for inducing points until sparse model implemented.
    - "moving": up to P of the robot's readings, evenly spaced along its path.
      As the path grows the spacing changes, so slot j drifts along the path,
      and a newer site in slot j overwrites a receiver's older site somewhere
      else (the receiver loses what the old site told it).
    - "stable": every reading the robot has taken, and slot j is reading j
      forever (P is ignored). Re-sending a slot refreshes a site at the same
      place, so replacing the cached site never loses or double-counts data.
    - "grid": the same fixed grid_side x grid_side grid for every robot, and
      slot j is grid point j forever. Unlike the on-path modes, most points
      sit between readings, where the sender's posterior variance is well
      above the noise, so deflating (removing the prior) really matters.
      Points far from anything the robot has seen are uninformative (v = inf)
      and never sent, so in effect it shares a grid over its explored area.
    """
    if slots == "stable":
        return gp.X
    if slots == "grid":
        return grid(grid_side)
    # P evenly spaced positions from 0 to N-1 (rounded down to whole numbers)
    # - np.unique(...) removes repeats, which happens early when N < P
    take = np.unique(np.linspace(0, len(gp.X) - 1, min(P, len(gp.X))).astype(int))
    return gp.X[take]


def expected_nlpd(mean, var, truth, noise_var):
    """Mean negative log predictive density of a fresh noisy reading at each test point.

    The predictive for a reading y* = f + e is N(mean, var + noise_var). Averaging
    -log p(y*) over the reading noise e gives, per point,
        0.5 * log(2 pi s2) + ((truth - mean)^2 + noise_var) / (2 s2),  s2 = var + noise_var.
    Lower is better. Unlike RMSE it also punishes a variance that is too small
    (overconfident) or too large (underconfident) for the actual error.
    """
    s2 = var + noise_var
    return float(
        np.mean(
            0.5 * np.log(2 * np.pi * s2) + ((truth - mean) ** 2 + noise_var) / (2 * s2)
        )
    )


def make_packet(cfg, i, t, pos, gp, heard_pos, cache, sent, X_ref, rng):
    """Robot i's packet at step t: its header plus the sites cfg.policy picks."""
    idx, X, y, v = make_sites(gp, summary_points(gp, cfg.n_inducing, cfg.slots, cfg.grid_side))
    cand = np.flatnonzero(np.isfinite(v))  # uninformative points are never sent
    view = SenderView(
        i=i,
        X=X[cand],
        v=v[cand],
        kernel=gp.kernel,
        X_ref=X_ref,
        rng=rng,
        heard_pos=heard_pos,
        cache=cache,
        sent=sent,
        noise_var=cfg.noise_std**2,
        slot=idx[cand],
        comm_every=cfg.comm_every,
    )
    pick = POLICIES[cfg.policy].select(view, cfg.k)
    send = np.sort(cand[pick])  # back to slot order
    if cfg.fusion == "naive":
        # Ablation to send the posterior itself to be treated as a reading
        # by receivers
        y, v = gp.mean(X), gp.var(X)
    return Packet(i, t, pos.copy(), idx[send], X[send], y[send], v[send])


def known_positions(j, pos, pos_log):
    """Where robot j thinks the team is (M, 2): its own position, and for each
    teammate the last position it heard. A teammate never heard from is at inf,
    so it owns no Voronoi cell (voronoi_labels never picks it)."""
    known = np.full_like(pos, np.inf)
    known[j] = pos[j]
    for i, heard in enumerate(pos_log[j]):
        if i != j and heard:
            known[i] = heard[-1]
    return known


def cache_arrays(cache):
    """Turn a cache {(sender, idx): (x, y, v)} into arrays X (n, 2), y (n,), v (n,)."""
    if not cache:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    # cache.values() is a list of (x, y, v) triples, and
    # zip(...) regroups all x's, y's, and v's
    X, y, v = zip(*cache.values())
    return np.array(X), np.array(y), np.array(v)


def fused_map(j, Xq, models, caches, pooled=None):
    """Robot j's map at Xq - its own GP conditioned on its cached sites (or the centralized oracle's)."""
    if pooled is not None:
        return pooled.mean(Xq), pooled.var(Xq)
    # *cache_arrays(caches[j]) -> X_sites, y_sites, v_sites
    return condition_on_sites(models[j], *cache_arrays(caches[j]), Xq)


def run(cfg: SimConfig, record: bool = False) -> dict:
    """Run one mission, return everything needed to plot/score results.

    record=True also keeps every robot's fused map on the test grid and the
    sites it holds at every step (for animations).
    """
    assert cfg.policy in POLICIES, f"unknown policy {cfg.policy!r}"
    assert cfg.slots in ALL_SLOT_MODES, f"unknown slot mode {cfg.slots!r}"
    # Slot ids travel as uint8 (comms.SITE_BYTES), and stable slots use one per reading
    assert cfg.slots != "stable" or cfg.steps <= 256, "stable slots need steps <= 256"
    assert cfg.slots != "grid" or cfg.grid_side**2 <= 256, "grid slots need grid_side <= 16"
    assert cfg.comm_every >= 1, "comm_every must be at least 1"
    assert cfg.fusion in ("sites", "naive"), f"unknown fusion {cfg.fusion!r}"
    # (separate) random streams for field, start positions, and sensor noise
    field_rng, start_rng, noise_rng, packet_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(cfg.seed).spawn(4)
    ]
    field = GPSampleField(field_rng, cfg.lengthscale)
    X_test, X_plan = grid(cfg.test_grid), grid(cfg.plan_grid)
    truth = field.value(X_test)

    def new_gp():
        return ExactGP(cfg.lengthscale, 1.0, cfg.noise_std**2)

    models = [new_gp() for _ in range(cfg.n_robots)]
    caches = [{} for _ in range(cfg.n_robots)]  # robot j's received sites
    # pos_log[i][j]: the positions robot i has heard robot j broadcast
    pos_log = [[[] for _ in range(cfg.n_robots)] for _ in range(cfg.n_robots)]
    # sent[i][idx]: (x, v) of the last site robot i sent in slot idx
    sent = [{} for _ in range(cfg.n_robots)]
    pooled = new_gp() if POLICIES[cfg.policy].centralized else None

    # same-paths bound: one GP on all team readings (on thjeir exact paths)
    # Does no planning, so better as a reference for an "ideal" map
    same_paths = new_gp()

    pos = start_rng.uniform(0.0, 1.0, (cfg.n_robots, 2))
    paths, rmse, nlpd, payload, header = [], [], [], [], 0
    rmse_pooled = []  # same-paths bound's RMSE measured at each step
    maps, held, sent_slots = [], [], []  # only filled when record=True

    # Mission loop
    for t in range(cfg.steps):
        # Each robot takes a (noisy) sensor reading
        y = field.value(pos) + cfg.noise_std * noise_rng.standard_normal(cfg.n_robots)
        for i, gp in enumerate(models):
            # Keeps shape (1,2) instead of (2,)
            # which is what add_data expects
            gp.add_data(pos[i : i + 1], y[i : i + 1])
        if pooled is not None:
            # Add whole team's readings
            pooled.add_data(pos, y)
        same_paths.add_data(pos, y)
        paths.append(pos.copy())

        # On talk steps everyone broadcasts to everyone else (full mesh). The
        # centralized oracle is the no-limits bound, so it ignores comm_every.
        talk = pooled is not None or (t + 1) % cfg.comm_every == 0
        packets = [
            make_packet(
                cfg,
                i,
                t,
                pos[i],
                gp,
                pos_log[i],
                caches[i],
                sent[i],
                X_plan,
                packet_rng,
            )
            for i, gp in enumerate(models)
            if talk
        ]
        for pkt in packets:
            header += HEADER_BYTES
            for a, x, vs in zip(pkt.idx, pkt.X, pkt.v):
                sent[pkt.sender][int(a)] = (x, vs)
            for j in range(cfg.n_robots):
                if j == pkt.sender:
                    continue
                pos_log[j][pkt.sender].append(pkt.pos)
                for a, x, ys, vs in zip(pkt.idx, pkt.X, pkt.y, pkt.v):
                    # If key (sender, idx) already exists, replace it.
                    # Index-keyed cache: j holds at most one site per
                    # neighbor slot (n_inducing for moving slots,
                    # one per neighbor reading for stable slots)
                    # e.g. (1, 7) means robot 1's slot 7
                    caches[j][(pkt.sender, int(a))] = (x, ys, vs)
        payload.append(sum(p.payload_bytes() for p in packets))

        # Score the team-averaged RMSE and NLPD of each robot's own map
        errors, nlpds, step_maps = [], [], []
        for j in range(cfg.n_robots):
            mean, var = fused_map(j, X_test, models, caches, pooled)
            errors.append(np.sqrt(np.mean((mean - truth) ** 2)))
            nlpds.append(expected_nlpd(mean, var, truth, cfg.noise_std**2))
            step_maps.append((mean, var))
        rmse.append(np.mean(errors))
        nlpd.append(np.mean(nlpds))
        rmse_pooled.append(np.sqrt(np.mean((same_paths.mean(X_test) - truth) ** 2)))
        if record:
            maps.append(step_maps)
            # Per robot: locations (n, 2) and senders (n,) of the sites it holds
            held.append(
                [
                    (
                        np.array([x for x, _, _ in c.values()]).reshape(-1, 2),
                        np.array([s for s, _ in c], dtype=int),
                    )
                    for c in caches
                ]
            )
            # Per sender: the slot ids it sent (every other robot replaced those sites)
            sent_slots.append(
                [pkt.idx.copy() for pkt in packets]
                if talk
                else [np.zeros(0, dtype=int) for _ in range(cfg.n_robots)]
            )

        # Each robot plans its goal and heads for its most uncertain point
        # in its Voronoi cell, built from where it last heard its teammates
        goals = []
        for j in range(cfg.n_robots):
            labels = voronoi_labels(X_plan, known_positions(j, pos, pos_log))
            _, var = fused_map(j, X_plan, models, caches, pooled)
            goals.append(choose_goal(j, X_plan, labels, var))
        pos = np.array(
            [step_towards(pos[i], goals[i], cfg.step_len) for i in range(cfg.n_robots)]
        )

    return {
        "cfg": cfg,
        "field": field,
        "models": models,
        "caches": caches,
        "pooled": pooled,
        "paths": np.array(paths),  # (steps, n_robots, 2)
        "rmse": np.array(rmse),  # (steps,)
        "nlpd": np.array(nlpd),  # (steps,) team-averaged, see expected_nlpd
        "rmse_pooled": np.array(rmse_pooled),  # (steps,) same-paths bound
        "payload_bytes": np.array(payload),  # (steps,) whole team, 0 on silent steps
        "header_bytes": header,
        # record=True only: (steps, n_robots, 2, n_test) with [:, :, 0] mean, [:, :, 1] var
        "maps": np.array(maps) if record else None,
        # record=True only: held[t][j] = (site locations, senders) robot j holds after step t
        "held_sites": held if record else None,
        # record=True only: sent_slots[t][i] = slot ids robot i sent at step t
        "sent_slots": sent_slots if record else None,
    }
