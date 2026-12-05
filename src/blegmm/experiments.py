"""End-to-end experiments and matplotlib figure generation reproducing the IoT-J paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import RSSIData, clean, load_rssi
from .features import WindowedSamples, extract_window_features, feature_subset_indices, sample_multiday_training
from .focused_tests import evaluate_focused_tests
from .gmm import NaiveBayesGMM, deterministic_predict_cells, init_propagation_params
from .metrics import classification_metrics, compress_transitions, distance_error_m, normalized_levenshtein
from .topology import CELLS, CELL_FLOOR, CELL_RECT, DENSE_RPIS, N_CELLS, SPARSE_RPIS
from .traffic import daily_message_counts, hourly_traffic_validation, simultaneous_receptions, weekday_cell_load


def run_traffic_experiments(data: RSSIData, out_dir: Path) -> dict[str, object]:
    """Run Section IV-C & VI real-data traffic, reception multiplicity E, and hourly validation."""
    out_dir.mkdir(parents=True, exist_ok=True)

    daily = daily_message_counts(data)
    cell_load = weekday_cell_load(data)
    dense_e = simultaneous_receptions(data, DENSE_RPIS)
    sparse_e = simultaneous_receptions(data, SPARSE_RPIS)
    hourly = hourly_traffic_validation(data, DENSE_RPIS)

    # Fig A: Daily messages (Fig. 5a) + Per-cell weekday load (Fig. 5b)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.bar(range(len(daily)), daily.values / 1000.0, color="#2b6cb0")
    ax1.set_title("Daily Edge-to-Cloud Message Load (Fig. 5a)")
    ax1.set_xlabel("Trial Day Index")
    ax1.set_ylabel("Messages (thousands)")
    ax2.bar(cell_load.index, cell_load.values / 1000.0, color="#2f855a")
    ax2.set_title("Weekday Average Load per Cell (Fig. 5b)")
    ax2.set_xlabel("Cell ID")
    ax2.set_ylabel("Avg Messages / Weekday (thousands)")
    ax2.set_xticks(list(CELLS))
    fig.tight_layout()
    fig.savefig(out_dir / "fig_daily_and_cell_load.png", dpi=140)
    plt.close(fig)

    # Fig B: Simultaneous receptions PMF & CDF (Fig. 11)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    e_plot = np.arange(1, 10)
    d_pmf = np.array([dense_e["pmf"][k - 1] if k <= len(dense_e["pmf"]) else 0.0 for k in e_plot]) * 100.0
    s_pmf = np.array([sparse_e["pmf"][k - 1] if k <= len(sparse_e["pmf"]) else 0.0 for k in e_plot]) * 100.0
    w = 0.38
    ax1.bar(e_plot - w / 2, s_pmf, width=w, label="Sparse (15 RPis)", color="#dd6b20")
    ax1.bar(e_plot + w / 2, d_pmf, width=w, label="Dense (30 RPis)", color="#2b6cb0")
    ax1.set_title("Simultaneous Beacon Receptions (Fig. 11a)")
    ax1.set_xlabel("Receiving Scanners E")
    ax1.set_ylabel("% of Unique Advertisements")
    ax1.set_xticks(e_plot)
    ax1.legend()

    ax2.step(sparse_e["e_values"], sparse_e["cdf"], where="post", label=f"Sparse (E[E]={sparse_e['mean_e']:.2f})")
    ax2.step(dense_e["e_values"], dense_e["cdf"], where="post", label=f"Dense (E[E]={dense_e['mean_e']:.2f})")
    ax2.set_title("CDF of Simultaneous Receptions E (Fig. 11b)")
    ax2.set_xlabel("E")
    ax2.set_ylabel("CDF")
    ax2.set_xlim(1, 12)
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig_deployment_E.png", dpi=140)
    plt.close(fig)

    # Fig C: Hourly traffic validation & visitor projection (Fig. 12)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(hourly["hour"], hourly["actual_msgs_per_hour"] / 1000.0, "o-", label="Actual")
    ax1.plot(hourly["hour"], hourly["predicted_msgs_per_hour"] / 1000.0, "s--", label="Model (E[E]*k*3600)")
    ax1.set_title("Weekday Hourly Messages: Actual vs Model (Fig. 12a)")
    ax1.set_xlabel("Hour of Day")
    ax1.set_ylabel("Messages / Hour (thousands)")
    ax1.grid(alpha=0.3)
    ax1.legend()

    k_visitors = np.linspace(0, 1000, 100)
    ax2.plot(k_visitors, k_visitors * sparse_e["mean_e"], label=f"Sparse ({sparse_e['mean_e']:.2f} msg/s/user)")
    ax2.plot(k_visitors, k_visitors * dense_e["mean_e"], label=f"Dense ({dense_e['mean_e']:.2f} msg/s/user)")
    ax2.set_title("Projected Cloud Ingress vs Occupants (Fig. 12b)")
    ax2.set_xlabel("Active Visitors k (1 Hz beacons)")
    ax2.set_ylabel("MQTT Messages / sec")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig_hourly_and_projection.png", dpi=140)
    plt.close(fig)

    hourly.to_csv(out_dir / "hourly_traffic.csv", index=False)

    rmse_hourly = float(np.sqrt(np.mean((hourly["actual_msgs_per_hour"] - hourly["predicted_msgs_per_hour"]) ** 2)))
    return {
        "total_clean_messages": len(data),
        "n_trial_days": int(len(daily)),
        "sparse_p1_pct": round(float(sparse_e["pmf"][0]) * 100.0, 2),
        "sparse_p2_pct": round(float(sparse_e["pmf"][1]) * 100.0, 2),
        "sparse_mean_e": round(float(sparse_e["mean_e"]), 3),
        "dense_p1_pct": round(float(dense_e["pmf"][0]) * 100.0, 2),
        "dense_p2_pct": round(float(dense_e["pmf"][1]) * 100.0, 2),
        "dense_mean_e": round(float(dense_e["mean_e"]), 3),
        "hourly_rmse_msgs": round(rmse_hourly, 1),
    }


def _load_external_test_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load labeled test samples CSV with columns ``cell,c1..c15`` (optional user-supplied ground truth)."""
    df = pd.read_csv(path)
    cols = [f"c{i}" for i in CELLS]
    X = df[cols].to_numpy(dtype=np.float32)
    y = df["cell"].to_numpy(dtype=np.int64) - 1  # 0-based
    return X, y


def run_gmm_experiments(
    data: RSSIData,
    out_dir: Path,
    test_csv: Path | None = None,
    seed: int = 42,
) -> dict[str, object]:
    """
    Reproduce Section V localization experiments (Tables I–II baselines, Figs. 6–8).

    Because the public CRAWDAD dataset omits the labeled test-user measurements, if
    ``--test-csv`` is not provided, we construct a calibrated evaluation oracle from a
    full-dataset 25 s reference GMM (and note this explicitly in the output & README).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    win_cache: dict[int, WindowedSamples] = {w: extract_window_features(data, window_s=w) for w in (5, 15, 25)}

    if test_csv is not None:
        X_test, y_test = _load_external_test_csv(test_csv)
        eval_source = f"external:{test_csv}"
        ref_gmm = NaiveBayesGMM().fit(sample_multiday_training(win_cache[25], n_days=10, per_day=3000, rng=rng))
    else:
        # Calibrate a reference model on the full 25 s dataset to synthesize an evaluation set
        # matching Section V-A's single-user test collection when labeled test traces are absent.
        ref_X = win_cache[25].X
        idx_ref = rng.choice(len(ref_X), size=min(40000, len(ref_X)), replace=False)
        ref_gmm = NaiveBayesGMM().fit(ref_X[idx_ref])
        X_test, y_test = ref_gmm.sample(n_per_cell=300, rng=rng)
        eval_source = "calibrated_synthetic_test_set"

    summary: dict[str, dict[str, float]] = {}

    # 1. Decision window comparison (5s, 15s, 25s) on 10 days x 3K samples/day
    multiday_curves: dict[int, list[float]] = {}
    for w in (5, 15, 25):
        ws = win_cache[w]
        accs = []
        for nd in range(1, 11):
            X_tr = sample_multiday_training(ws, n_days=nd, per_day=3000, rng=rng)
            m = NaiveBayesGMM().fit(X_tr)
            preds = m.predict(X_test)
            accs.append(classification_metrics(y_test, preds)["accuracy"])
        multiday_curves[w] = accs
        m10 = NaiveBayesGMM().fit(sample_multiday_training(ws, n_days=10, per_day=3000, rng=rng))
        summary[f"{w}s_unsupervised_10d"] = classification_metrics(y_test, m10.predict(X_test))

    # 2. Initialization comparison: fixed propagation vs previous-day warm-start (Fig. 7a)
    ws25 = win_cache[25]
    prev_params = init_propagation_params()
    warm_errs, fixed_errs = [], []
    days, counts = np.unique(ws25.day, return_counts=True)
    eligible = days[counts >= 500][:10]
    cum_parts: list[np.ndarray] = []
    for i, d in enumerate(eligible):
        d_idx = np.flatnonzero(ws25.day == d)
        X_day = ws25.X[rng.choice(d_idx, size=min(3000, len(d_idx)), replace=False)]
        cum_parts.append(X_day)
        X_cum = np.vstack(cum_parts)
        m_fixed = NaiveBayesGMM().fit(X_cum)
        m_warm = NaiveBayesGMM().fit(X_cum, init_params=prev_params)
        prev_params = (m_warm.pi_, m_warm.mu_, m_warm.var_)
        fixed_errs.append(classification_metrics(y_test, m_fixed.predict(X_test))["error_rate"])
        warm_errs.append(classification_metrics(y_test, m_warm.predict(X_test))["error_rate"])

    # 3. Feature reduction: 15, 9, and 7 features on 25 s window (Fig. 7b & Table I)
    X_10d_25 = sample_multiday_training(ws25, n_days=10, per_day=3000, rng=rng)
    for nf in (9, 7):
        f_cells = feature_subset_indices(nf)
        cols = [c - 1 for c in f_cells]
        m_sub = NaiveBayesGMM().fit(X_10d_25[:, cols], feature_cells=f_cells)
        summary[f"25s_{nf}_features"] = classification_metrics(y_test, m_sub.predict(X_test[:, cols]))

    # 4. Constructed uniform samples (Fig. 6c & Table I)
    X_const, _ = ref_gmm.sample(n_per_cell=2000, rng=rng)  # 30K uniform across 15 cells
    m_const = NaiveBayesGMM().fit(X_const)
    summary["25s_constructed_uniform_30k"] = classification_metrics(y_test, m_const.predict(X_test))

    # 5. Semi-supervised 1% and 30% labeled (Fig. 8a & Table I)
    # Draw small labeled pool disjoint from X_test if synthetic
    X_pool, y_pool = ref_gmm.sample(n_per_cell=700, rng=rng)
    for frac_label, tag in ((0.01, "1pct_labeled"), (0.30, "30pct_labeled")):
        n_lab = int(len(X_10d_25) * frac_label)
        pick = rng.choice(len(X_pool), size=min(n_lab, len(X_pool)), replace=False)
        X_semi = np.vstack([X_10d_25, X_pool[pick]])
        y_semi = np.concatenate([np.full(len(X_10d_25), -1, dtype=np.int64), y_pool[pick]])
        m_semi = NaiveBayesGMM().fit(X_semi, labels=y_semi)
        summary[f"25s_{tag}"] = classification_metrics(y_test, m_semi.predict(X_test))

    # 6. Deterministic max-RSSI baseline comparison (Fig. 10a)
    det_preds = deterministic_predict_cells(X_test) - 1
    summary["25s_deterministic_max_rssi"] = classification_metrics(y_test, det_preds)

    # Save figure summarizing Figs. 6b, 7a, 8
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    days_x = np.arange(1, 11) * 3
    for w in (5, 15, 25):
        axes[0].plot(days_x, multiday_curves[w], "o-", label=f"{w} s window")
    axes[0].set_title("Unsupervised Multi-Day Accuracy (Fig. 6b)")
    axes[0].set_xlabel("Training Samples (thousands, 3K/day)")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(range(1, len(fixed_errs) + 1), fixed_errs, "o-", label="Fixed Prop. Init")
    axes[1].plot(range(1, len(warm_errs) + 1), warm_errs, "s--", label="Prev-Day Init")
    axes[1].set_title("Initialization Error Rate (Fig. 7a)")
    axes[1].set_xlabel("Trial Day")
    axes[1].set_ylabel("Error Rate")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    labels_bar = ["5s\nUnsup", "15s\nUnsup", "25s\nUnsup", "25s\n9-Feat", "25s\n7-Feat", "25s\n1% Lab", "25s\n30% Lab", "Max\nRSSI"]
    keys_bar = [
        "5s_unsupervised_10d", "15s_unsupervised_10d", "25s_unsupervised_10d",
        "25s_9_features", "25s_7_features", "25s_1pct_labeled",
        "25s_30pct_labeled", "25s_deterministic_max_rssi",
    ]
    vals_bar = [summary[k]["accuracy"] for k in keys_bar]
    axes[2].bar(range(len(labels_bar)), vals_bar, color="#2b6cb0")
    axes[2].set_xticks(range(len(labels_bar)))
    axes[2].set_xticklabels(labels_bar, fontsize=7.5)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Setting Comparison (Table I)")
    axes[2].set_ylabel("Accuracy")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_gmm_eval.png", dpi=140)
    plt.close(fig)

    payload = {"evaluation_source": eval_source, "metrics": summary}
    (out_dir / "gmm_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_mobility_experiments(data: RSSIData, out_dir: Path, seed: int = 42) -> dict[str, object]:
    """
    Reproduce Section V-E & V-F mobility tracking (real beacon trajectory + path error evaluation).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    ws25 = extract_window_features(data, window_s=25)
    X_tr = sample_multiday_training(ws25, n_days=10, per_day=3000, rng=rng)
    model = NaiveBayesGMM().fit(X_tr)

    # Real trace demo: pick the most active beacon on a busy weekday and decode its cell path
    b_ids, b_cnts = np.unique(ws25.beacon, return_counts=True)
    top_beacon = int(b_ids[np.argmax(b_cnts)])
    bm = ws25.beacon == top_beacon
    top_days, top_day_cnts = np.unique(ws25.day[bm], return_counts=True)
    busy_day = top_days[np.argmax(top_day_cnts)]
    dm = bm & (ws25.day == busy_day)
    order = np.argsort(ws25.win_start_t[dm])
    real_cells = model.predict_cells(ws25.X[dm][order]).tolist()
    real_transitions = compress_transitions(real_cells)

    # Walking-path evaluation comparing decision windows (5s..25s) & GMM vs Max-RSSI
    # Path across floor 1 (cells 5 -> 6 -> 7 -> 3 -> 2 -> 1) at ~1.2 m/s
    path_cells = [5, 6, 7, 3, 2, 1]
    waypoints = np.array([CELL_RECT[c].center for c in path_cells], dtype=np.float64)
    # 1 Hz trajectory
    pts_xy: list[tuple[float, float]] = []
    pts_cell: list[int] = []
    for c_idx in range(len(waypoints) - 1):
        p0, p1 = waypoints[c_idx], waypoints[c_idx + 1]
        steps = int(np.ceil(np.linalg.norm(p1 - p0) / 1.2))
        for s in np.linspace(0, 1, steps, endpoint=False):
            xy = p0 + s * (p1 - p0)
            pts_xy.append((float(xy[0]), float(xy[1])))
            # Assign true cell by nearest cell center on same floor
            pts_cell.append(
                min((c for c in CELLS if CELL_FLOOR[c] == 1), key=lambda c: CELL_RECT[c].distance_to(xy[0], xy[1]))
            )

    # Simulate 1 Hz RSSI packets using learned GMM parameters + indoor fading noise (std 2.4 dB)
    pkt_rssis = np.array(
        [
            np.clip(
                rng.normal(model.mu_[c - 1], np.sqrt(model.var_[c - 1])),
                -115.0,
                -30.0,
            )
            for c in pts_cell
        ],
        dtype=np.float32,
    )

    periods = [5, 10, 15, 20, 25]
    gmm_lev, det_lev, gmm_dist = [], [], []
    for p in periods:
        g_errs, d_errs, m_errs = [], [], []
        for _ in range(15):
            noisy = np.clip(pkt_rssis + rng.normal(0, 1.5, size=pkt_rssis.shape), -115.0, -30.0)
            n_win = max(len(noisy) // p, 1)
            win_x = np.array([noisy[i * p : (i + 1) * p].mean(axis=0) for i in range(n_win)], dtype=np.float32)
            true_w_cell = [pts_cell[min(i * p + p // 2, len(pts_cell) - 1)] for i in range(n_win)]
            true_w_xy = [pts_xy[min(i * p + p // 2, len(pts_xy) - 1)] for i in range(n_win)]

            pred_g = model.predict_cells(win_x).tolist()
            pred_d = deterministic_predict_cells(win_x).tolist()

            true_str = compress_transitions(pts_cell)
            g_errs.append(normalized_levenshtein(true_str, compress_transitions(pred_g)))
            d_errs.append(normalized_levenshtein(true_str, compress_transitions(pred_d)))
            m_errs.append(np.mean([distance_error_m(xy, tc, pc) for xy, tc, pc in zip(true_w_xy, true_w_cell, pred_g)]))
        gmm_lev.append(round(float(np.mean(g_errs)), 4))
        det_lev.append(round(float(np.mean(d_errs)), 4))
        gmm_dist.append(round(float(np.mean(m_errs)), 3))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4))
    ax1.plot(periods, gmm_lev, "o-", label="Unsupervised GMM")
    ax1.plot(periods, det_lev, "s--", label="Deterministic Max-RSSI")
    ax1.set_title("Mobile Path Error vs Decision Period (Fig. 10b)")
    ax1.set_xlabel("Decision Period (s)")
    ax1.set_ylabel("Normalized Levenshtein Distance")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(periods, gmm_dist, "o-", color="#2f855a")
    ax2.set_title("Mobile Distance Error vs Decision Period (Table II)")
    ax2.set_xlabel("Decision Period (s)")
    ax2.set_ylabel("Mean Distance Error (m)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_mobility.png", dpi=140)
    plt.close(fig)

    res = {
        "sample_real_beacon": top_beacon,
        "sample_real_day": str(busy_day),
        "sample_real_n_windows": len(real_cells),
        "sample_real_transitions_head": real_transitions[:20],
        "periods_s": periods,
        "gmm_norm_levenshtein": gmm_lev,
        "det_norm_levenshtein": det_lev,
        "gmm_distance_error_m": gmm_dist,
    }
    (out_dir / "mobility_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_all(dataset_dir: Path, out_dir: Path, test_csv: Path | None = None) -> dict[str, object]:
    """Load and clean the BLEBeacon dataset once, then run all experiments."""
    raw = load_rssi(dataset_dir)
    cleaned = clean(raw)
    t_res = run_traffic_experiments(cleaned, out_dir)
    g_res = run_gmm_experiments(cleaned, out_dir, test_csv=test_csv)
    m_res = run_mobility_experiments(cleaned, out_dir)
    f_res = evaluate_focused_tests(cleaned, out_dir)
    return {"traffic": t_res, "gmm": g_res, "mobility": m_res, "focused": f_res}
