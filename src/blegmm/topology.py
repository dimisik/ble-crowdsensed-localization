"""
Facility topology for the NCSU EB-II three-floor BLE testbed.

The cell layout comes from Fig. 4 of the IoT-J paper (``latex/floors.pdf``): 15 virtual
cells of ~18 m side across three floors, covered by 25 localization scanners.
The scanner-to-RPi-ID mapping was recovered by overlaying that figure on Fig. 1 of the
dataset report (``BLEBeacon Dataset_v2.pdf``), which labels every RPi.

Coordinates are in meters, per floor, derived from the paper's figure
(172 px ≈ 18 m cell side → 0.1047 m/px). They are approximate and are only used for
(a) the log-distance initialization of the GMM means and (b) the distance-error metric.
"""

from __future__ import annotations

from dataclasses import dataclass

CELL_SIDE_M = 18.0
_M_PER_PX = CELL_SIDE_M / 172.0

N_CELLS = 15
CELLS = tuple(range(1, N_CELLS + 1))

# Paper Fig. 4: localization scanners per cell (25 total). RPis not listed here
# (rpi-03, -04, -11, -15, -21, -30, -31) were installed but not used by the
# localization model in the paper.
CELL_TO_RPIS: dict[int, tuple[str, ...]] = {
    1: ("rpi-22",),
    2: ("rpi-23", "rpi-24", "rpi-27"),
    3: ("rpi-25", "rpi-13"),
    4: ("rpi-00", "rpi-01", "rpi-02"),
    5: ("rpi-26",),
    6: ("rpi-28",),
    7: ("rpi-29", "rpi-08"),
    8: ("rpi-14",),
    9: ("rpi-16",),
    10: ("rpi-17", "rpi-18"),
    11: ("rpi-19", "rpi-20"),
    12: ("rpi-12",),
    13: ("rpi-10",),
    14: ("rpi-09", "rpi-07"),
    15: ("rpi-06", "rpi-05"),
}
RPI_TO_CELL: dict[str, int] = {r: c for c, rs in CELL_TO_RPIS.items() for r in rs}
LOCALIZATION_RPIS = tuple(sorted(RPI_TO_CELL))

CELL_FLOOR: dict[int, int] = {c: (1 if c <= 7 else 2 if c <= 11 else 3) for c in CELLS}

# Floor of every installed RPi (dataset report Fig. 1); used by the traffic analysis.
RPI_FLOOR: dict[str, int] = {
    **{f"rpi-{i:02d}": 1 for i in (0, 1, 2, 8, 13, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)},
    **{f"rpi-{i:02d}": 2 for i in (14, 15, 16, 17, 18, 19, 20, 21)},
    **{f"rpi-{i:02d}": 3 for i in (3, 4, 5, 6, 7, 9, 10, 11, 12)},
}

# Deployment scenarios of Section VI: dense = 30 scanners (rpi-00..29; rpi-30/31 were
# barely active), sparse = 15 scanners (assumed one per localization cell — the paper
# does not list which 15 were used).
DENSE_RPIS = tuple(f"rpi-{i:02d}" for i in range(30))
SPARSE_RPIS = tuple(rs[0] for _, rs in sorted(CELL_TO_RPIS.items()))


@dataclass(frozen=True)
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def distance_to(self, x: float, y: float) -> float:
        """Euclidean distance from point (x, y) to the rectangle (0 if inside)."""
        dx = max(self.x0 - x, 0.0, x - self.x1)
        dy = max(self.y0 - y, 0.0, y - self.y1)
        return (dx * dx + dy * dy) ** 0.5


def _r(x0: float, y0: float, x1: float, y1: float, ox: float, oy: float) -> Rect:
    return Rect((x0 - ox) * _M_PER_PX, (y0 - oy) * _M_PER_PX, (x1 - ox) * _M_PER_PX, (y1 - oy) * _M_PER_PX)


# Cell rectangles (pixel borders read from floors.pdf, converted to per-floor meters).
_F1, _F2, _F3 = (30, 83), (783, 83), (783, 360)
CELL_RECT: dict[int, Rect] = {
    1: _r(30, 83, 200, 253, *_F1),
    2: _r(200, 83, 372, 253, *_F1),
    3: _r(372, 83, 543, 253, *_F1),
    4: _r(543, 83, 715, 253, *_F1),
    5: _r(30, 253, 200, 425, *_F1),
    6: _r(200, 253, 372, 425, *_F1),
    7: _r(372, 253, 543, 425, *_F1),
    8: _r(783, 83, 955, 253, *_F2),
    9: _r(955, 83, 1130, 253, *_F2),
    10: _r(1130, 83, 1300, 253, *_F2),
    11: _r(1300, 83, 1470, 253, *_F2),
    12: _r(783, 360, 955, 530, *_F3),
    13: _r(955, 360, 1130, 530, *_F3),
    14: _r(1130, 360, 1300, 530, *_F3),
    15: _r(1300, 360, 1470, 530, *_F3),
}


def cell_center_distance(c1: int, c2: int) -> float:
    """Distance (m) between two cell centers; ``inf`` if on different floors."""
    if CELL_FLOOR[c1] != CELL_FLOOR[c2]:
        return float("inf")
    (x1, y1), (x2, y2) = CELL_RECT[c1].center, CELL_RECT[c2].center
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
