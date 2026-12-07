"""Likelihood sites: define what a robot sends (deflation) and how a receiver uses them (fusion)"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular


def deflate(mean, var, prior_var, prior_mean=0.0, min_ratio=0.99, floor=1e-4):
    """Posterior marginals at some points -> likelihood sites (y_site, v_site).

    A site is a pretend measurement y_site with noise variance v_site, chosen so
    the prior conditioned on it gives back exactly (mean, var):
        v_site = (1/var - 1/prior_var)^-1
        y_site = m0 + (mean - m0) * (prior_var + v_site) / prior_var
    Points with var >= min_ratio * prior_var carry almost no info,
    getting v_site = inf (never sent) and y_site = m0.
    """
    mean = np.asarray(mean, dtype=float)
    var = np.asarray(var, dtype=float)
    # If var >= 0.99 * prior var, robot learned almost nothing there, and
    # 1/var - 1/prior_var would be ~0, resulting in a large or even negative v~
    # Mark as inf ("no information") instead, and those will never be sent.
    informative = var < min_ratio * prior_var

    # Everything starts off as uninformative (inf)
    v_site = np.full(var.shape, np.inf)

    # Precision = 1/variance (representing how sure you are)
    # posterior precision = prior precision + data precision
    # => data precision = 1/var - 1/prior_var
    # =: v_site = 1 / data precision
    v_site[informative] = 1.0 / (1.0 / var[informative] - 1.0 / prior_var)
    # v~ is never below 1e-4 * prior var (floor)
    v_site = np.maximum(v_site, floor * prior_var)

    # The measurement that would pull the prior mean to mean given v_site
    # A point the sender is unsure about gets a larger stretch and big noise (matters less)
    y_site = np.full(mean.shape, prior_mean)
    gain = (prior_var + v_site[informative]) / prior_var
    # y_site is prior_mean for uninformative points so we do not get any inf * 0 = nan
    y_site[informative] = prior_mean + (mean[informative] - prior_mean) * gain
    return y_site, v_site


def condition_on_sites(model, X_sites, y_sites, v_sites, Xq):
    """Fused map at Xq: the model's own posterior conditioned on received sites.

        mean(x) = mu(x) + S(x, Xc) [S(Xc, Xc) + diag(v)]^-1 (y - mu(Xc))
        var(x)  = s(x)  - S(x, Xc) [S(Xc, Xc) + diag(v)]^-1 S(Xc, x)
    where mu, S, and s are the model's posterior mean, covariance, and variance.
    Sites with v = inf carry no info and are skipped.

    This function prevents double-counting as follows:
    - prior is counted once (inside the receiver's own model)
    - receiver's own data is counted once (also inside its model)
    - each neighbor's data is counted once (inside that neighbor's sites)
    """
    # Drop inf sites (uninformative)
    keep = np.isfinite(v_sites)
    Xc, yc, vc = X_sites[keep], y_sites[keep], v_sites[keep]
    if len(Xc) == 0:
        return model.mean(Xq), model.var(Xq)

    # same as K + noise_var * I, but using posterior covariance
    # each site has its own noise (np.diag(vc))
    L = cho_factor(model.cov(Xc, Xc) + np.diag(vc), lower=True)
    # (n_sites, n_queries)
    S_cq = model.cov(Xc, Xq)
    # cho_solve(L, yc - model.mean(Xc)) is the same as alpha, giving
    # one weight per site based on how surprised the receiver is by each site value
    # (yc - mean at that spot)
    # S_cq.T @ ... is (queries, sites) @ (sites,)
    #  --> (queries,) - one correction per map point
    mean = model.mean(Xq) + S_cq.T @ cho_solve(L, yc - model.mean(Xc))
    # See _whiten() in gp.py
    V = solve_triangular(L[0], S_cq, lower=True)
    # (V**2).sum(axis=0) is same as var in gp.py
    # - .sum(axis=0) adds over rows (down each col)
    #   to give one number per query point
    var = np.maximum(model.var(Xq) - (V**2).sum(axis=0), 0.0)
    return mean, var


def make_sites(model, Z):
    """Candidate sites at the points Z (the model's posterior there with the prior removed).

    Returns (idx, X, y_site, v_site), where idx[j] = j is the j-th summary point
    """
    y_site, v_site = deflate(
        model.mean(Z), model.var(Z), model.signal_var, model.prior_mean
    )
    return np.arange(len(Z)), Z, y_site, v_site
