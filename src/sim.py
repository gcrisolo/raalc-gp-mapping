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
    n_inducing: int = 20  # P: summary points per robot (candidate sites)
    k: int = 3  # num of sites per packet for k-limited policies (17 bytes per site)
    steps: int = 60  # Reduced from 150 -> 60 to add time pressure (increase difficulty)
    step_len: float = 0.04  # max dist. a robot moves per step (travel budget B)
    noise_std: float = 0.05  # sensor noise standard deviation
    lengthscale: float = 0.08  # used for true field and robots' GPs (fixed theta)
    # reduced from 0.15 -> 0.08 to increase field difficulty
    test_grid: int = 50  # 50 x 50 points for RMSE
    plan_grid: int = 25  # 25 x 25 candidate goals for the planner
    seed: int = 0


def summary_points(gp, P):
    """Up to P of the robot's own measurement locations evenly spaced along its path.

    Stand-in for inducing points until sparse model implemented.
    """
    # P evenly spaced positions from 0 to N-1 (rounded down to whole numbers)
    # - np.unique(...) removes repeats, which happens early when N < P
    take = np.unique(np.linspace(0, len(gp.X) - 1, min(P, len(gp.X))).astype(int))
    return gp.X[take]


def make_packet(cfg, i, t, pos, gp, heard_pos, cache, sent, X_ref, rng):
    """Robot i's packet for round t: its header plus the sites cfg.policy picks."""
    idx, X, y, v = make_sites(gp, summary_points(gp, cfg.n_inducing))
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
    )
    pick = POLICIES[cfg.policy].select(view, cfg.k)
    send = np.sort(cand[pick])  # back to slot order
    return Packet(i, t, pos.copy(), idx[send], X[send], y[send], v[send])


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


def run(cfg: SimConfig) -> dict:
    """Run one mission, return everything needed to plot/score results"""
    assert cfg.policy in POLICIES, f"unknown policy {cfg.policy!r}"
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
    pos = start_rng.uniform(0.0, 1.0, (cfg.n_robots, 2))
    paths, rmse, payload, header = [], [], [], 0

    # Mission loop
    for t in range(cfg.steps):
        # Each robot takes a (noisy) sensor reading
        y = field.value(pos) + cfg.noise_std * noise_rng.standard_normal(cfg.n_robots)
        for i, gp in enumerate(models):
            # Keeps shape (1,2) instead of (2,)
            # which is what add_data expects
            gp.add_data(pos[i : i + 1], y[i : i + 1])
        if pooled is not None:
            pooled.add_data(pos, y)
        paths.append(pos.copy())

        # Everyone broadcasts their info to everyone else (full mesh)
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
                    # Index-keyed cache to ensure j holds at
                    # most n_inducing sites per neighbor
                    # e.g. (1, 7) means robot 1's summary point 7
                    caches[j][(pkt.sender, int(a))] = (x, ys, vs)
        payload.append(sum(p.payload_bytes() for p in packets))

        # Score the team-averaged RMSE of each robot's own map
        errors = []
        for j in range(cfg.n_robots):
            mean, _ = fused_map(j, X_test, models, caches, pooled)
            errors.append(np.sqrt(np.mean((mean - truth) ** 2)))
        rmse.append(np.mean(errors))

        # Each robot plans its goal and heads for its most uncertain point
        # in its Voronoi cell
        labels = voronoi_labels(X_plan, pos)
        goals = []
        for j in range(cfg.n_robots):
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
        "payload_bytes": np.array(payload),  # (steps,) whole team, per round
        "header_bytes": header,
    }
