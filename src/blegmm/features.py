"""Windowed RSSI feature extraction and multi-day sampling (Section IV-C & V-A)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import NOISE_FLOOR_DBM, RSSIData, day_of
from .topology import CELLS, LOCALIZATION_RPIS, N_CELLS, RPI_TO_CELL


@dataclass
class WindowedSamples:
    """Feature matrix of per-beacon, per-window averaged RSSI vectors."""

    X: np.ndarray  # float32, shape (K, 15), columns correspond to cells 1..15
    beacon: np.ndarray  # int16, shape (K,)
    win_start_t: np.ndarray  # int64, shape (K,)
    day: np.ndarray  # datetime64[D], shape (K,)
    window_s: int

    def __len__(self) -> int:
        return len(self.X)

    def subset(self, mask: np.ndarray) -> "WindowedSamples":
        return WindowedSamples(
            X=self.X[mask],
            beacon=self.beacon[mask],
            win_start_t=self.win_start_t[mask],
            day=self.day[mask],
            window_s=self.window_s,
        )


def _rpi_num(rpi_name: str) -> int:
    return int(rpi_name.split("-")[1])


def extract_window_features(
    data: RSSIData,
    window_s: int = 25,
    rpis: tuple[str, ...] = LOCALIZATION_RPIS,
) -> WindowedSamples:
    """
    Aggregate raw RSSI packets into fixed-length decision windows (Section IV-C).

    For each ``(beacon_id, window_idx)``:
    1. Average all RSSI observations per physical RPi in ``rpis``.
    2. Collapse same-cell RPis into a single virtual scanner by taking the maximum
       of the per-RPi window averages inside each cell.
    3. Fill missing cells in the 15-D feature vector with ``-115.0`` dBm.
    """
    if window_s <= 0:
        raise ValueError(f"window_s must be positive, got {window_s}")

    allowed_nums = np.array([_rpi_num(r) for r in rpis], dtype=np.int8)
    mask = np.isin(data.rpi, allowed_nums)
    if not np.any(mask):
        empty_f = np.empty((0, N_CELLS), dtype=np.float32)
        return WindowedSamples(
            X=empty_f,
            beacon=np.empty(0, dtype=np.int16),
            win_start_t=np.empty(0, dtype=np.int64),
            day=np.empty(0, dtype="datetime64[D]"),
            window_s=window_s,
        )

    b = data.beacon[mask].astype(np.int64)
    w = (data.t[mask] // window_s).astype(np.int64)
    r = data.rpi[mask].astype(np.int64)
    s = data.rssi[mask].astype(np.float64)

    # Bit-pack (beacon [20b], window [32b], rpi [6b]) into int64 for fast grouping
    key_rpi = (b << 38) | (w << 6) | r
    order = np.argsort(key_rpi, kind="mergesort")
    ks = key_rpi[order]
    ss = s[order]

    split_idx = np.concatenate(([0], np.flatnonzero(np.diff(ks) != 0) + 1))
    uk = ks[split_idx]
    sums = np.add.reduceat(ss, split_idx)
    counts = np.diff(np.append(split_idx, len(ks)))
    rpi_means = (sums / counts).astype(np.float32)

    # Map physical RPi -> virtual cell (1..15) and take max across in-cell RPis
    lut = np.zeros(64, dtype=np.int64)
    for rpi_name, cell_id in RPI_TO_CELL.items():
        lut[_rpi_num(rpi_name)] = cell_id
    ur = uk & 0x3F
    uc = lut[ur]
    ubw = uk >> 6  # (beacon << 32) | win

    key_cell = (ubw << 5) | uc
    corder = np.argsort(key_cell, kind="mergesort")
    cks = key_cell[corder]
    cm = rpi_means[corder]

    csplit = np.concatenate(([0], np.flatnonzero(np.diff(cks) != 0) + 1))
    ucks = cks[csplit]
    cell_max = np.maximum.reduceat(cm, csplit)

    ubw_each = ucks >> 5
    col_idx = (ucks & 0x1F) - 1  # 0..14
    ubw_unique, row_idx = np.unique(ubw_each, return_inverse=True)

    X = np.full((len(ubw_unique), N_CELLS), NOISE_FLOOR_DBM, dtype=np.float32)
    X[row_idx, col_idx] = cell_max

    beacons = (ubw_unique >> 32).astype(np.int16)
    win_start_t = (ubw_unique & 0xFFFFFFFF).astype(np.int64) * window_s
    return WindowedSamples(
        X=X,
        beacon=beacons,
        win_start_t=win_start_t,
        day=day_of(win_start_t),
        window_s=window_s,
    )


def feature_subset_indices(n_features: int) -> tuple[int, ...]:
    """
    Deterministic subset of ``n_features`` cells (out of 15) across all 3 floors.

    Used to reproduce the reduced-feature experiment of Section V-C (15, 9, and 7 features).
    """
    if n_features == 15:
        return CELLS
    if n_features == 9:
        # 4 on floor 1, 3 on floor 2, 2 on floor 3
        return (1, 3, 5, 7, 8, 10, 11, 12, 14)
    if n_features == 7:
        # 3 on floor 1, 2 on floor 2, 2 on floor 3
        return (1, 4, 6, 8, 11, 12, 15)
    raise ValueError(f"Unsupported n_features={n_features}; expected 15, 9, or 7.")


def sample_multiday_training(
    samples: WindowedSamples,
    n_days: int,
    per_day: int = 3000,
    min_day_samples: int = 500,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Sample up to ``per_day`` windows from each of the first ``n_days`` active trial days.

    Matches Section V-A: adding 3,000 unlabeled samples per day across 1..10 days (up to 30K).
    """
    rng = rng or np.random.default_rng(42)
    days, counts = np.unique(samples.day, return_counts=True)
    eligible = days[counts >= min_day_samples]
    chosen_days = eligible[:n_days]
    picked: list[np.ndarray] = []
    for d in chosen_days:
        idx = np.flatnonzero(samples.day == d)
        take = min(per_day, len(idx))
        picked.append(rng.choice(idx, size=take, replace=False))
    if not picked:
        return np.empty((0, samples.X.shape[1]), dtype=np.float32)
    all_idx = np.concatenate(picked)
    rng.shuffle(all_idx)
    return samples.X[all_idx]
