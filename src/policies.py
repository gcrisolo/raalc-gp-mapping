"""Communication policies: which of its candidate sites a robot puts in each packet.

Every packet carries a header (sender, round, position) no matter the policy.
A policy only decides which likelihood sites go with it.

To add a policy:
  1. write a function  select(s: SenderView, k: int) -> indices into s.X / s.v
  2. give it a row in POLICIES (below the policy functions)
"""

# typing.Callable works but is deprecated
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, solve_triangular


@dataclass
class SenderView:
    """What robot i knows when it picks which sites to send.

    X and v hold only its informative candidate sites (uninformative ones
    are never sent), so a policy returns indices into them.
    """

    i: int
    X: np.ndarray  # (n, 2) candidate site locations
    v: np.ndarray  # (n,) candidate site noise variances
    kernel: Callable  # prior kernel k(A, B)
    X_ref: np.ndarray  # (r, 2) points whose variance ALC tries to lower
    rng: np.random.Generator
    heard_pos: list  # heard_pos[j]: positions robot j has broadcast, as heard by i
    cache: dict  # sites i has received {(sender, idx): (x, y, v)}
    sent: dict  # i's last sent site in each slot {idx: (x, v)}
    noise_var: float  # sensor noise variance (same for every robot)
    # slot[c]: slot id of candidate c (the key s.sent uses). None = candidate c is slot c
    slot: np.ndarray | None = None
    comm_every: int = 1  # steps between talks, so readings taken since the last talk

    @property
    def n(self):
        return len(self.v)

    @property
    def neighbors(self):
        return [j for j in range(len(self.heard_pos)) if j != self.i]


# Policies: each returns the indices of the candidates to send


def send_none(s, k):
    """Header only: neighbors learn where i is, nothing about the field.

    Used by the send_none policy.
    Also technically used by centralized_oracle, but that is only because
    that policy "cheats" by collecting all data at every timestep.
    """
    return np.arange(0)


def send_all(s, k):
    """Every informative candidate, in every packet (ignores k).

    Used by the full_share policy.
    """
    return np.arange(s.n)


def random_k(s, k):
    """k of the candidates, uniformly at random.

    Used by the k_sites_random policy.
    """
    pick = np.arange(s.n) < k  # min(k, n) Trues, then Falses
    s.rng.shuffle(pick)
    return np.flatnonzero(pick)


def alc_prior(s, k):
    """Greedy ALC against the prior (receiver-agnostic).

    Used by the k_sites_ALC_prior policy.

    The k sites that most lower the variance over X_ref of a map with no data.
    Ignores what anyone already knows, so it tends to resend the same sites.
    """
    no_obs = np.zeros((0, 2)), np.zeros(0)
    return greedy_alc([belief_cov(s.kernel, *no_obs, s.X, s.X_ref)], s.v, k)


def alc_path(s, k):
    """Greedy ALC against each neighbor's belief, gains summed over neighbors.

    Used by the k_sites_ALC_path policy.

    Each belief is rebuilt from the neighbor's broadcast positions plus the
    sites it holds (neighbor_obs). Sites far from where a neighbor has been,
    and from sites it already has, lower its variance most and get chosen.
    Approximation: a site replaces the receiver's cached site in the same
    slot, but the gain treats it as an extra observation.
    """
    beliefs = [
        belief_cov(s.kernel, *neighbor_obs(s, j), s.X, s.X_ref) for j in s.neighbors
    ]
    return greedy_alc(beliefs, s.v, k)


def spread(n, m):
    """m evenly spaced positions in 0..n-1, newest (n-1) first, oldest (0) last.

    n=11, m=3 -> [10, 5, 0]. Halves round up (toward newer). Positions are
    distinct whenever m <= n (the spacing is then at least 1).
    """
    if m <= 0 or n <= 0:
        return np.zeros(0, dtype=int)
    return np.floor(np.linspace(n - 1, 0, min(m, n)) + 0.5).astype(int)


def evenly_spaced(s, k):
    """k candidates evenly spaced over slot order, never resending a slot if it can.

    Used by the k_sites_evenly_spaced policy.

    Candidates come in slot order, which for stable slots is the order the
    readings were taken, so this spreads the k sites along the robot's path.
    It spaces them over the slots it has NOT sent yet: with 11 sites and slot
    5 already sent it picks 10, 6, 0 rather than 10, 5, 0. Only when fewer
    than k slots are unsent does it fill the packet with repeats, again
    evenly spaced, over the slots it has sent.
    """
    slot = np.arange(s.n) if s.slot is None else s.slot
    was_sent = np.array([int(a) in s.sent for a in slot], dtype=bool)
    fresh, old = np.flatnonzero(~was_sent), np.flatnonzero(was_sent)
    pick = fresh[spread(len(fresh), k)]
    pick = np.concatenate([pick, old[spread(len(old), k - len(pick))]])
    return pick


def recent_window(s, k):
    """k candidates evenly spaced over only the newest comm_every candidates.

    Used by the k_sites_recent_window policy.

    With stable slots and robots talking every comm_every steps, those are
    exactly the readings taken since the last talk (none sent before). With
    10 steps between talks and k = 3 it sends window positions 9, 5, 0. If
    k >= comm_every it sends the whole window and no more.
    """
    start = max(0, s.n - s.comm_every)
    return start + spread(s.n - start, k)


def most_recent(s, k):
    """The k newest candidates (last k in slot order).

    Used by the k_sites_most_recent policy.
    """
    return np.arange(max(0, s.n - k), s.n)


@dataclass(frozen=True)
class Policy:
    select: Callable  # (SenderView, k) -> indices of the candidates to send
    centralized: bool = False  # True: every robot's map is one GP on all raw data


POLICIES = {
    "position_only": Policy(send_none),
    "k_sites_random": Policy(random_k),
    "k_sites_ALC_prior": Policy(alc_prior),
    "k_sites_ALC_path": Policy(alc_path),
    "k_sites_evenly_spaced": Policy(evenly_spaced),
    "k_sites_recent_window": Policy(recent_window),
    "k_sites_most_recent": Policy(most_recent),
    "full_share": Policy(send_all),
    "centralized_oracle": Policy(send_none, centralized=True),
}


# ALC machinery


def belief_cov(kernel, Xo, vo, Xc, Xr):
    """Covariances of a belief: the GP prior conditioned on observations at Xo
    with noise variances vo (n_obs,).

    Returns C = cov(Xc, Xc) (n, n) and B = cov(Xc, Xr) (n, r).
    Only where the observations were taken and how noisy they were matters,
    not their values, so a sender can rebuild a neighbor's belief from the
    neighbor's broadcast positions and the sites it is known to hold.
    """
    C, B = kernel(Xc, Xc), kernel(Xc, Xr)
    if len(Xo) == 0:
        return C, B
    L = cho_factor(kernel(Xo, Xo) + np.diag(vo), lower=True)
    # Same whitening trick as ExactGP._whiten
    Wc = solve_triangular(L[0], kernel(Xo, Xc), lower=True)
    Wr = solve_triangular(L[0], kernel(Xo, Xr), lower=True)
    return C - Wc.T @ Wc, B - Wc.T @ Wr


def greedy_alc(beliefs, v, k):
    """Greedy ALC: pick k sites, each time the one that most lowers the summed
    variance over the reference points, given the sites already picked.

    beliefs is a list of (C, B) pairs from belief_cov, one per receiver
    (gains are summed over them). v (n,) is the candidates' site noise.
    Conditioning a belief on site s lowers the variance at reference point r by
        B[s, r]^2 / (C[s, s] + v[s])
    and afterwards C and B get the matching rank-1 update, so later picks
    only get credit for what s did not already cover.
    Returns the picked candidate indices in pick order.
    """
    beliefs = [(C.copy(), B.copy()) for C, B in beliefs]
    chosen = []
    for _ in range(min(k, len(v))):
        gain = np.zeros(len(v))
        for C, B in beliefs:
            gain += (B**2).sum(axis=1) / (np.maximum(np.diag(C), 0.0) + v)
        gain[chosen] = -np.inf
        s = int(np.argmax(gain))
        chosen.append(s)
        for C, B in beliefs:
            # c[n] = cov(n, s) / (var(s) + v_s), the "Kalman gain" of site s
            c = C[:, s] / (C[s, s] + v[s])
            B -= np.outer(c, B[s])
            C -= np.outer(c, C[s])
    return chosen


def neighbor_obs(s, j):
    """What sender s knows neighbor j's map is conditioned on, as
    (locations (n, 2), noise variances (n,)).

    - j's own readings, at the positions j has broadcast (noise_var each)
    - sites j holds from third robots: in a full mesh the sender heard the
      same broadcasts, so these are its cached sites from anyone but j
    - sites the sender itself has sent (its last site in each slot)
    """
    Xp = np.array(s.heard_pos[j]).reshape(-1, 2)
    third = [(x, vs) for (sender, _), (x, _, vs) in s.cache.items() if sender != j]
    held = third + list(s.sent.values())
    Xs = np.array([x for x, _ in held]).reshape(-1, 2)
    vs = np.array([v for _, v in held])
    return np.vstack([Xp, Xs]), np.concatenate([np.full(len(Xp), s.noise_var), vs])
