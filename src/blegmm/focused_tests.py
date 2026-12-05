"""Real labeled ground-truth evaluation using Tests 1–14 from data/focused_tests."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import MAX_VALID_RSSI_DBM, NOISE_FLOOR_DBM, RSSIData
from .features import extract_window_features, sample_multiday_training
from .gmm import NaiveBayesGMM, deterministic_predict_cells
from .metrics import classification_metrics, compress_transitions, normalized_levenshtein
from .topology import CELLS

DEFAULT_FOCUSED_DIR = Path(__file__).resolve().parents[2] / "data" / "focused_tests"


def load_focused_manifest(focused_dir: Path = DEFAULT_FOCUSED_DIR) -> list[dict[str, object]]:
    """Load transcribed Tests 1–14 ground-truth metadata."""
    data = json.loads((focused_dir / "focused_tests_manifest.json").read_text(encoding="utf-8"))
    return list(data["tests"])


def load_focused_rssi(focused_dir: Path = DEFAULT_FOCUSED_DIR) -> RSSIData:
    """Load cleaned RSSI packets for the 14 focused-test beacons."""
    df = pd.read_csv(focused_dir / "rssi_focused_tests.csv")
    t = pd.to_datetime(df["time_seen"], format="%Y-%m-%d %H:%M:%S")
    raw = RSSIData(
        beacon=pd.to_numeric(df["beacon_id"]).to_numpy(np.int16),
        rpi=df["rpi_id"].astype(str).str.slice(4).astype(np.int8).to_numpy(),
        rssi=pd.to_numeric(df["rssi"]).to_numpy(np.float32),
        t=t.to_numpy(dtype="datetime64[s]").astype(np.int64),
    )
    m = (raw.rssi >= NOISE_FLOOR_DBM) & (raw.rssi <= MAX_VALID_RSSI_DBM)
    return raw.subset(m)


def extract_stationary_test_set(
    window_s: int = 25,
    focused_dir: Path = DEFAULT_FOCUSED_DIR,
    export_csv: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Slice stationary intervals of Tests 1–14 into labeled feature vectors ``(X, y_idx, meta)``.

    Returns ``X`` of shape ``(K, 15)`` and 0-based ``y_idx`` in ``0..14``.
    """
    manifest = load_focused_manifest(focused_dir)
    raw = load_focused_rssi(focused_dir)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    meta_rows: list[dict[str, object]] = []

    for test in manifest:
        intervals = test["stationary_intervals"]
        if not intervals:
            continue
        bid = int(test["beacon_id"])
        sub = raw.subset(raw.beacon == bid)
        if len(sub) == 0:
            continue
        t0 = int(sub.t.min())
        for off_start, off_end, cell_id, loc_note in intervals:
            win_sub = sub.subset((sub.t >= t0 + int(off_start)) & (sub.t <= t0 + int(off_end)))
            if len(win_sub) == 0:
                continue
            ws = extract_window_features(win_sub, window_s=window_s)
            if len(ws) == 0:
                continue
            xs.append(ws.X)
            ys.append(np.full(len(ws), int(cell_id) - 1, dtype=np.int64))
            for k in range(len(ws)):
                meta_rows.append(
                    {
                        "cell": int(cell_id),
                        "test_id": int(test["test_id"]),
                        "beacon_id": bid,
                        "location": str(loc_note),
                        "win_start_t": int(ws.win_start_t[k]),
                    }
                )

    if not xs:
        raise RuntimeError(f"No stationary windows extracted from {focused_dir}")

    X = np.vstack(xs)
    y = np.concatenate(ys)
    meta = pd.DataFrame(meta_rows)

    if export_csv:
        df_out = meta[["cell", "test_id", "beacon_id", "location"]].copy()
        for i, c in enumerate(CELLS):
            df_out[f"c{c}"] = np.round(X[:, i], 3)
        df_out.to_csv(focused_dir / f"labeled_stationary_{window_s}s.csv", index=False)

    return X, y, meta


def evaluate_focused_tests(
    crowd_data: RSSIData,
    out_dir: Path,
    focused_dir: Path = DEFAULT_FOCUSED_DIR,
    seed: int = 42,
) -> dict[str, object]:
    """
    Evaluate crowd-trained NaiveBayesGMM models against real Tests 1–14 ground truth.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    manifest = load_focused_manifest(focused_dir)
    focused_raw = load_focused_rssi(focused_dir)

    stationary_summary: dict[str, dict[str, float]] = {}
    stationary_models: dict[int, NaiveBayesGMM] = {}
    stationary_sets: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for w in (5, 15, 25):
        X_test, y_test, _ = extract_stationary_test_set(window_s=w, focused_dir=focused_dir, export_csv=(w == 25))
        ws_crowd = extract_window_features(crowd_data, window_s=w)
        X_tr = sample_multiday_training(ws_crowd, n_days=10, per_day=3000, rng=rng)
        gmm = NaiveBayesGMM().fit(X_tr)
        stationary_models[w] = gmm
        stationary_sets[w] = (X_test, y_test)

        gmm_m = classification_metrics(y_test, gmm.predict(X_test))
        det_m = classification_metrics(y_test, deterministic_predict_cells(X_test) - 1)
        stationary_summary[f"{w}s_gmm_unsupervised"] = {**gmm_m, "n_samples": int(len(y_test))}
        stationary_summary[f"{w}s_deterministic"] = {**det_m, "n_samples": int(len(y_test))}

    # Semi-supervised 5-fold check on 25 s real stationary windows
    X_25, y_25 = stationary_sets[25]
    ws_25 = extract_window_features(crowd_data, window_s=25)
    X_tr_25 = sample_multiday_training(ws_25, n_days=10, per_day=3000, rng=rng)
    perm = rng.permutation(len(y_25))
    folds = np.array_split(perm, 5)
    semi_preds = np.empty_like(y_25)
    for f_idx in range(5):
        val_idx = folds[f_idx]
        tr_lab_idx = np.concatenate([folds[j] for j in range(5) if j != f_idx])
        X_semi = np.vstack([X_tr_25, X_25[tr_lab_idx]])
        y_semi = np.concatenate([np.full(len(X_tr_25), -1, dtype=np.int64), y_25[tr_lab_idx]])
        m_semi = NaiveBayesGMM().fit(X_semi, labels=y_semi)
        semi_preds[val_idx] = m_semi.predict(X_25[val_idx])
    stationary_summary["25s_gmm_semisup_5fold"] = {
        **classification_metrics(y_25, semi_preds),
        "n_samples": int(len(y_25)),
    }

    # Mobile/mixed trajectory tests across decision periods (5..25 s)
    gmm25 = stationary_models[25]
    mobile_tests = [t for t in manifest if t["mode"] in ("mobile", "mixed") and len(t["expected_cells"]) >= 4]
    periods = [5, 10, 15, 20, 25]
    traj_gmm_err: list[float] = []
    traj_det_err: list[float] = []
    per_test_25s: list[dict[str, object]] = []

    for p in periods:
        g_errs, d_errs = [], []
        for t in mobile_tests:
            bid = int(t["beacon_id"])
            expected = [int(c) for c in t["expected_cells"]]
            sub = focused_raw.subset(focused_raw.beacon == bid)
            ws = extract_window_features(sub, window_s=p)
            order = np.argsort(ws.win_start_t)
            X_seq = ws.X[order]
            pred_g = compress_transitions(gmm25.predict_cells(X_seq).tolist())
            pred_d = compress_transitions(deterministic_predict_cells(X_seq).tolist())
            eg = normalized_levenshtein(expected, pred_g)
            ed = normalized_levenshtein(expected, pred_d)
            g_errs.append(eg)
            d_errs.append(ed)
            if p == 25:
                per_test_25s.append(
                    {
                        "test_id": int(t["test_id"]),
                        "beacon_id": bid,
                        "expected_cells": expected,
                        "gmm_cells": pred_g,
                        "det_cells": pred_d,
                        "gmm_norm_levenshtein": round(eg, 4),
                        "det_norm_levenshtein": round(ed, 4),
                    }
                )
        traj_gmm_err.append(round(float(np.mean(g_errs)), 4))
        traj_det_err.append(round(float(np.mean(d_errs)), 4))

    # Plot comparison on real focused tests
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    wins = [5, 15, 25]
    g_acc = [stationary_summary[f"{w}s_gmm_unsupervised"]["accuracy"] for w in wins]
    d_acc = [stationary_summary[f"{w}s_deterministic"]["accuracy"] for w in wins]
    x = np.arange(len(wins))
    ax1.bar(x - 0.18, g_acc, width=0.35, label="Unsupervised GMM", color="#2b6cb0")
    ax1.bar(x + 0.18, d_acc, width=0.35, label="Deterministic Max-RSSI", color="#dd6b20")
    ax1.axhline(
        stationary_summary["25s_gmm_semisup_5fold"]["accuracy"],
        color="#2f855a",
        linestyle="--",
        label=f"Semi-Sup 25s ({stationary_summary['25s_gmm_semisup_5fold']['accuracy']:.2f})",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{w} s" for w in wins])
    ax1.set_ylim(0, 1.05)
    ax1.set_title("Real Stationary Ground Truth (Tests 3,5,7–12,14)")
    ax1.set_ylabel("Accuracy")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    ax2.plot(periods, traj_gmm_err, "o-", label="Unsupervised GMM (25s model)")
    ax2.plot(periods, traj_det_err, "s--", label="Deterministic Max-RSSI")
    ax2.set_title("Real Walking Path Error (Tests 1–7, 12–13)")
    ax2.set_xlabel("Decision Period (s)")
    ax2.set_ylabel("Mean Normalized Levenshtein")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_focused_real_eval.png", dpi=140)
    plt.close(fig)

    res = {
        "n_stationary_windows_25s": int(len(y_25)),
        "stationary_cells_covered": sorted({int(c + 1) for c in y_25}),
        "stationary_metrics": stationary_summary,
        "trajectory_periods_s": periods,
        "trajectory_gmm_norm_levenshtein": traj_gmm_err,
        "trajectory_det_norm_levenshtein": traj_det_err,
        "per_trajectory_25s": per_test_25s,
    }
    (out_dir / "focused_test_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
