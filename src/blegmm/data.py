"""Loading and cleaning the public BLEBeacon RSSI Report (CRAWDAD unm/blebeacon)."""

from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[3] / "BLEBeacon-Dataset"

TRIAL_START = pd.Timestamp("2016-09-15")
TRIAL_END = pd.Timestamp("2016-10-18")  # exclusive

NOISE_FLOOR_DBM = -115.0
# Readings above this are physically implausible for a 0 dBm beacon (the raw file
# contains a handful of positive "RSSI" values).
MAX_VALID_RSSI_DBM = -30.0
# Beacon IDs with fewer packets than this are stray/test tags, not trial participants
# (63 IDs appear in the file, 46 participants took part in the trial).
MIN_PACKETS_PER_PARTICIPANT = 20_000
# Beacon IDs reserved for the 14 labeled focused tests (Tests 1-14 in data/focused_tests).
FOCUSED_TEST_BEACON_IDS = (9, 20, 23, 24, 28, 42, 46, 54, 60, 63, 82, 84, 85, 87)


@dataclass
class RSSIData:
    """Columnar RSSI Report: one row per (packet, receiving RPi)."""

    beacon: np.ndarray  # int16
    rpi: np.ndarray  # int8, numeric part of "rpi-XX"
    rssi: np.ndarray  # float32, dBm
    t: np.ndarray  # int64, seconds since epoch (naive local time as recorded)

    def __len__(self) -> int:
        return len(self.t)

    def subset(self, mask: np.ndarray) -> "RSSIData":
        return RSSIData(self.beacon[mask], self.rpi[mask], self.rssi[mask], self.t[mask])

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "beacon": self.beacon,
                "rpi": np.char.add("rpi-", np.char.zfill(self.rpi.astype(str), 2)),
                "rssi": self.rssi,
                "time": pd.to_datetime(self.t, unit="s"),
            }
        )


def _read_raw(dataset_dir: Path) -> RSSIData:
    files = sorted(glob.glob(str(dataset_dir / "RSSI Report" / "*.csv")))
    if not files:
        raise FileNotFoundError(f"No RSSI Report CSVs under {dataset_dir / 'RSSI Report'}")
    parts = []
    for f in files:
        d = pd.read_csv(f, dtype=str)
        d = d[d["entry_id"] != "entry_id"]  # each part repeats the header
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    t = pd.to_datetime(df["time_seen"], format="%Y-%m-%d %H:%M:%S")
    return RSSIData(
        beacon=pd.to_numeric(df["beacon_id"]).to_numpy(np.int16),
        rpi=df["rpi_id"].str.slice(4).astype(np.int8).to_numpy(),
        rssi=pd.to_numeric(df["rssi"]).to_numpy(np.float32),
        t=t.to_numpy(dtype="datetime64[s]").astype(np.int64),
    )


def load_rssi(dataset_dir: Path | str = DEFAULT_DATASET_DIR, cache: Path | str | None = None) -> RSSIData:
    """Load the raw RSSI Report (all 10 CSV parts), caching to ``.npz`` for fast reloads."""
    dataset_dir = Path(dataset_dir)
    cache = Path(cache) if cache else dataset_dir / ".rssi_cache.npz"
    if cache.exists():
        z = np.load(cache)
        return RSSIData(z["beacon"], z["rpi"], z["rssi"], z["t"])
    data = _read_raw(dataset_dir)
    try:
        np.savez(cache, beacon=data.beacon, rpi=data.rpi, rssi=data.rssi, t=data.t)
    except OSError:
        pass
    return data


def clean(data: RSSIData, trial_only: bool = True, participants_only: bool = True) -> RSSIData:
    """Drop implausible RSSI, pre/post-trial packets and stray beacon IDs."""
    m = (data.rssi >= NOISE_FLOOR_DBM) & (data.rssi <= MAX_VALID_RSSI_DBM)
    if trial_only:
        lo = int(np.datetime64(TRIAL_START.isoformat(), "s").astype(np.int64))
        hi = int(np.datetime64(TRIAL_END.isoformat(), "s").astype(np.int64))
        m &= (data.t >= lo) & (data.t < hi)
    out = data.subset(m)
    if participants_only:
        ids, counts = np.unique(out.beacon, return_counts=True)
        keep = ids[(counts >= MIN_PACKETS_PER_PARTICIPANT) & (~np.isin(ids, FOCUSED_TEST_BEACON_IDS))]
        out = out.subset(np.isin(out.beacon, keep))
    return out


def day_of(t: np.ndarray) -> np.ndarray:
    """Calendar day (datetime64[D]) of epoch-second timestamps."""
    return t.astype("datetime64[s]").astype("datetime64[D]")
