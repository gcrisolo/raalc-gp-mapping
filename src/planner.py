"""Robot planning logic with dynamic Voronoi cells and a highest variance goal."""

import numpy as np


def voronoi_labels(points, positions):
    """Index of the nearest robot for every point.

    points is (n, 2), positions is (M, 2)
    result is (n,) with values 0..M-1
    """
    # Suppose n = 625 grid points, M = 3 robots.
    # points[:, None, :] turns (625, 2) ->  (625, 1, 2)
    # positions[None, :, :] turns (3, 2) -> (1,   3, 2)
    #  - 625 points, ...     , 2 coords [x, y]
    #  - ...       , 3 robots, 2 coords [x, y]
    # Subtract to get (625, 3, 2) via broadcasting
    #  - When one side has size 1, NumPy repeats it to match the other side
    #  - 625 points (rows), 3 robots, 2 coords
    #  - [p, r, :] is points[p] - positions[r] ((dx, dy) from robot r to point p)
    # .sum(axis=-1) adds dx^2+dy^2 along last axis (2 coords)
    sq_dist = ((points[:, None, :] - positions[None, :, :]) ** 2).sum(axis=-1)
    # Collapse over columns to return (625,)
    #  - each point's closest robot
    return sq_dist.argmin(axis=1)


def choose_goal(i, points, labels, var):
    """The point with the highest variance inside robot i's own Voronoi cell."""
    # Indices of all of robot i's points
    own_idx = np.flatnonzero(labels == i)
    if len(own_idx) == 0:
        # Happens if two robots sit on the same spot
        own_idx = np.arange(len(points))
    # var[own_idx] is variances at owned points
    # np.argmax(...) gives idx of point with greatest variance
    # own_idx[...] gives idx w.r.t full list of points
    # points[...] gives the (x,y) goal
    return points[own_idx[np.argmax(var[own_idx])]]


def step_towards(pos, goal, step_len):
    """Move in a straight line towards goal, at most step_len per step."""
    delta = goal - pos
    dist = np.linalg.norm(delta)
    if dist <= step_len:
        return goal.copy()
    return pos + delta * (step_len / dist)
