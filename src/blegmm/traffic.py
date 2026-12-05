"""Real-data MQTT message load and deployment impact analysis (Sections IV-C & VI)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import RSSIData
from .topology import CELL_TO_RPIS, DENSE_RPIS, SPARSE_RPIS


def _rpi_num(name: str) -> int:
    return int(name.split("-")[1])


def daily_message_counts(data: RSSIData) -> pd.Series:
    """Total edge-to-cloud RSSI messages per calendar day (Fig. 5a)."""
    days = pd.to_datetime(data.t, unit="s").floor("D")
    return pd.Series(1, index=days).groupby(level=0).sum().sort_index()


def weekday_cell_load(data: RSSIData) -> pd.Series:
    """
    Average weekday edge-to-cloud messages per localization cell (Section IV-C, Fig. 5b).

    Multi-RPi cells average the load across their assigned scanners so area popularity
    is comparable across cells.
    """
    dt = pd.to_datetime(data.t, unit="s")
    is_wd = dt.dayofweek < 5
    n_wd = int(dt[is_wd].normalize().nunique())
    rpi_wd = data.rpi[is_wd]
    counts = np.bincount(rpi_wd, minlength=32)

    out: dict[int, float] = {}
    for cell_id, rpis in sorted(CELL_TO_RPIS.items()):
        per_rpi = [counts[_rpi_num(r)] / max(n_wd, 1) for r in rpis]
        out[cell_id] = float(np.mean(per_rpi))
    return pd.Series(out, name="avg_weekday_msgs")


def simultaneous_receptions(data: RSSIData, rpis: tuple[str, ...]) -> dict[str, object]:
    """
    Empirical PMF and CDF of ``E`` = number of edge scanners receiving a single
    1 Hz beacon advertisement packet simultaneously (Section VI, Fig. 11).
    """
    allowed = np.array([_rpi_num(r) for r in rpis], dtype=np.int8)
    mask = np.isin(data.rpi, allowed)
    b = data.beacon[mask].astype(np.int64)
    t = data.t[mask].astype(np.int64)
    r = data.rpi[mask].astype(np.int64)

    # Deduplicate (beacon, t, rpi) in case of multiple receipts in the same second,
    # then count distinct RPis per (beacon, t).
    key_btr = (b << 42) | (t << 6) | r
    ubtr = np.unique(key_btr)
    if len(ubtr) == 0:
        return {
            "e_values": np.empty(0, dtype=np.int64),
            "pmf": np.empty(0, dtype=np.float64),
            "cdf": np.empty(0, dtype=np.float64),
            "mean_e": 0.0,
            "total_unique_packets": 0,
        }
    bt = ubtr >> 6
    split = np.concatenate(([0], np.flatnonzero(np.diff(bt) != 0) + 1))
    e_counts = np.diff(np.append(split, len(bt)))

    max_e = int(e_counts.max())
    hist = np.bincount(e_counts, minlength=max_e + 1)[1:]
    e_vals = np.arange(1, max_e + 1)
    pmf = hist / hist.sum()
    cdf = np.cumsum(pmf)
    mean_e = float(np.sum(e_vals * pmf))
    return {
        "e_values": e_vals,
        "pmf": pmf,
        "cdf": cdf,
        "mean_e": mean_e,
        "total_unique_packets": int(hist.sum()),
    }


def hourly_traffic_validation(data: RSSIData, rpis: tuple[str, ...] = DENSE_RPIS) -> pd.DataFrame:
    """
    Compare actual weekday average messages/hour against the capacity model
    ``E[E] * avg_active_users(hour) * 3600`` (Section VI, Fig. 12a).
    """
    allowed = np.array([_rpi_num(r) for r in rpis], dtype=np.int8)
    mask = np.isin(data.rpi, allowed)
    b = data.beacon[mask]
    t = data.t[mask]
    dt = pd.to_datetime(t, unit="s")
    is_wd = dt.dayofweek < 5
    b_wd = b[is_wd]
    t_wd = t[is_wd]
    dt_wd = dt[is_wd]
    n_wd = max(int(dt_wd.normalize().nunique()), 1)

    hours = dt_wd.hour.to_numpy()
    mean_e = float(simultaneous_receptions(data, rpis)["mean_e"])

    rows = []
    for h in range(24):
        hm = hours == h
        actual_per_wd = float(np.sum(hm)) / n_wd
        # Number of distinct (beacon, second) transmissions in hour h across weekdays
        key_bt = (b_wd[hm].astype(np.int64) << 36) | t_wd[hm].astype(np.int64)
        unique_tx = len(np.unique(key_bt))
        # Effective average concurrent active users during hour h: unique_tx / (3600 * n_wd)
        avg_k = unique_tx / (3600.0 * n_wd)
        predicted_per_wd = mean_e * avg_k * 3600.0
        rows.append(
            {
                "hour": h,
                "actual_msgs_per_hour": actual_per_wd,
                "predicted_msgs_per_hour": predicted_per_wd,
                "avg_active_beacons": avg_k,
            }
        )
    return pd.DataFrame(rows)
