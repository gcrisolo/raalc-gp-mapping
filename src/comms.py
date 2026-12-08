"""Defines what travels over the radio (packets of likelihood sites + their size in bytes)."""

from dataclasses import dataclass, field

import numpy as np

# Byte sizes (float32 values, small integer ids)
HEADER_BYTES = (
    1 + 2 + 2 * 4
)  # sender id (uint8) + round (uint16) + position (2 x float32)
SITE_BYTES = (
    1 + 2 * 4 + 2 * 4
)  # index (uint8) + location (2 x float32) + y~, v~ (2 x float32)


@dataclass
class Packet:
    """One radio frame from one robot.

    Header (sender, rnd, pos) is sent with every packet, telling the receiver where the sender is.
    rnd is the step the packet was sent at (robots only talk every SimConfig.comm_every steps).
    Packet carries k likelihood sites, each a tuple (index, x, y, y~, v~) at 17B
     - Site j is idx[j], X[j], y[j], v[j]
     - Position-only packet has k = 0
    """

    sender: int
    rnd: int
    pos: np.ndarray  # (2,)
    # field(default_factory=lambda: ...) is needed to produce default fresh arrays.
    #  - idx: np.ndarray = np.zeros(0) makes all packets share the same array object
    #  - default_factory function is called to make a new default each time
    # (k,) indices (represent which of the sender's inducing points a point is)
    #  - helpful to prevent double-counting of the same point
    idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    # (k, 2) sites
    X: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    # (k,) site values y~
    y: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # (k,) site variances v~
    v: np.ndarray = field(default_factory=lambda: np.zeros(0))

    # Allows you to do len(pkt) to get the # of sites
    def __len__(self) -> int:
        return len(self.idx)

    def payload_bytes(self) -> int:
        # Policy comparisons are best made over payload bytes
        # (header size is the same for all policies)
        return SITE_BYTES * len(self)
