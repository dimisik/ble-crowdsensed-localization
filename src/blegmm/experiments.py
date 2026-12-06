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
from .focused_tests import DEFAULT_FOCUSED_DIR, evaluate_focused_tests, load_focused_manifest, load_focused_rssi
from .gmm import NaiveBayesGMM, deterministic_predict_cells, init_propagation_params
from .metrics import classification_metrics, compress_transitions, normalized_levenshtein
from .topology import CELLS, DENSE_RPIS, SPARSE_RPIS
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


def run_mobility_experiments(
    data: RSSIData,
    out_dir: Path,
    seed: int = 42,
    focused_dir: Path = DEFAULT_FOCUSED_DIR,
) -> dict[str, object]:
    """
    Section V-E & V-F mobility tracking: crowd-trained models scored on the recorded focused-test paths.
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

    # Walking-path evaluation on the recorded focused-test trajectories (Section V-E, V-F)
    focused_raw = load_focused_rssi(focused_dir)
    paths = [t for t in load_focused_manifest(focused_dir) if t["mode"] in ("mobile", "mixed") and len(t["expected_cells"]) >= 4]

    periods = [5, 10, 15, 20, 25]
    predictors = {"gmm": model.predict_cells, "det": deterministic_predict_cells}
    errs: dict[str, list[list[float]]] = {k: [] for k in predictors}
    for p in periods:
        windows = []
        for t in paths:
            ws = extract_window_features(focused_raw.subset(focused_raw.beacon == int(t["beacon_id"])), window_s=p)
            windows.append((t["expected_cells"], ws.X[np.argsort(ws.win_start_t)]))
        for name, predict in predictors.items():
            errs[name].append(
                [normalized_levenshtein(expected, compress_transitions(predict(X).tolist())) for expected, X in windows]
            )
    mean = {k: [round(float(np.mean(e)), 4) for e in v] for k, v in errs.items()}
    std = {k: [round(float(np.std(e)), 4) for e in v] for k, v in errs.items()}

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(periods, mean["gmm"], yerr=std["gmm"], fmt="o-", capsize=3, label="Unsupervised GMM")
    ax.errorbar(periods, mean["det"], yerr=std["det"], fmt="s--", capsize=3, label="Deterministic Max-RSSI")
    ax.set_title(f"Path Error vs Decision Period ({len(paths)} recorded paths)")
    ax.set_xlabel("Decision Period (s)")
    ax.set_ylabel("Normalized Levenshtein Distance (mean, std)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig_mobility.png", dpi=140)
    plt.close(fig)

    res = {
        "sample_real_beacon": top_beacon,
        "sample_real_day": str(busy_day),
        "sample_real_n_windows": len(real_cells),
        "sample_real_transitions_head": real_transitions[:20],
        "path_test_ids": [int(t["test_id"]) for t in paths],
        "periods_s": periods,
        "gmm_norm_levenshtein": mean["gmm"],
        "gmm_norm_levenshtein_std": std["gmm"],
        "det_norm_levenshtein": mean["det"],
        "det_norm_levenshtein_std": std["det"],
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
