"""Mission loop where robots sense, update local GPs, and plan (no communication yet)"""

from dataclasses import dataclass

import numpy as np

from src.fields import GPSampleField, grid
from src.gp import ExactGP
from src.planner import choose_goal, step_towards, voronoi_labels


@dataclass
class SimConfig:
    n_robots: int = 3
    steps: int = 150
    step_len: float = 0.04  # max dist. a robot moves per step (travel budget B)
    noise_std: float = 0.05  # sensor noise standard deviation
    lengthscale: float = 0.15  # used for true field and robots' GPs (fixed theta)
    test_grid: int = 50  # 50 x 50 points for RMSE
    plan_grid: int = 25  # 25 x 25 candidate goals for the planner
    seed: int = 0


def run(cfg: SimConfig) -> dict:
    """Run one mission, return everything needed to plot/score results"""
    # (separate) random streams for field, start positions, and sensor noise
    field_rng, start_rng, noise_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(cfg.seed).spawn(3)
    ]
    field = GPSampleField(field_rng, cfg.lengthscale)
    X_test, X_plan = grid(cfg.test_grid), grid(cfg.plan_grid)
    truth = field.value(X_test)

    models = [
        ExactGP(cfg.lengthscale, 1.0, cfg.noise_std**2) for _ in range(cfg.n_robots)
    ]
    pos = start_rng.uniform(0.0, 1.0, (cfg.n_robots, 2))
    paths, rmse = [], []

    # Mission loop
    for t in range(cfg.steps):
        # Each robot takes a (noisy) sensor reading
        y = field.value(pos) + cfg.noise_std * noise_rng.standard_normal(cfg.n_robots)
        for i, gp in enumerate(models):
            # Keeps shape (1,2) instead of (2,)
            # which is what add_data expects
            gp.add_data(pos[i : i + 1], y[i : i + 1])
        paths.append(pos.copy())

        # Score the team-averaged RMSE of each robot's own map
        errors = [np.sqrt(np.mean((gp.mean(X_test) - truth) ** 2)) for gp in models]
        rmse.append(np.mean(errors))

        # Each robot plans its goal and heads for its most uncertain point
        # in its Voronoi cell
        labels = voronoi_labels(X_plan, pos)
        goals = [
            choose_goal(i, X_plan, labels, gp.var(X_plan))
            for i, gp in enumerate(models)
        ]
        pos = np.array(
            [step_towards(pos[i], goals[i], cfg.step_len) for i in range(cfg.n_robots)]
        )

    return {
        "cfg": cfg,
        "field": field,
        "models": models,
        "paths": np.array(paths),  # (steps, n_robots, 2)
        "rmse": np.array(rmse),  # (steps,)
    }
