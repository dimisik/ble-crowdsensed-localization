"""Evaluation metrics: OvA Accuracy, Precision, Recall, Normalized Levenshtein, Distance Error."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .topology import CELL_FLOOR, CELL_RECT, CELL_SIDE_M, N_CELLS


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int = N_CELLS,
) -> dict[str, float]:
    """
    Compute multi-class and One-vs-All metrics from Section V (Eqs. 7–9).

    ``y_true`` and ``y_pred`` use 0-based class indices ``0..n_classes-1``.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    total = len(yt)
    if total == 0:
        return {"ova_accuracy": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "error_rate": 0.0}

    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    tn = float(total) - tp - fp - fn

    ova_acc = float(np.mean((tp + tn) / total))
    acc = float(tp.sum() / total)
    prec = float(tp.sum() / max(tp.sum() + fp.sum(), 1.0))
    rec = float(tp.sum() / max(tp.sum() + fn.sum(), 1.0))
    return {
        "ova_accuracy": ova_acc,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "error_rate": 1.0 - acc,
    }


def levenshtein_distance(a: Sequence[int | str], b: Sequence[int | str]) -> int:
    """Standard Wagner-Fischer edit distance."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ai = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def normalized_levenshtein(actual: Sequence[int | str], estimated: Sequence[int | str]) -> float:
    """
    Metric Normalized Levenshtein Distance (Yujian & Bo, IEEE TPAMI 2007; Section V-E):
    ``2 * d / (len(a) + len(b) + d)`` in ``[0, 1]``.
    """
    if len(actual) == 0 and len(estimated) == 0:
        return 0.0
    d = levenshtein_distance(actual, estimated)
    return float((2.0 * d) / (len(actual) + len(estimated) + d))


def compress_transitions(seq: Sequence[int]) -> list[int]:
    """Collapse consecutive duplicate cell IDs (Fig. 9a path string representation)."""
    out: list[int] = []
    for c in seq:
        if not out or out[-1] != c:
            out.append(int(c))
    return out


def distance_error_m(true_xy: tuple[float, float], true_cell: int, pred_cell: int) -> float:
    """
    Euclidean distance error to the predicted cell border (Section V-F, Table II).

    Returns ``0.0`` when ``pred_cell == true_cell``. For cross-floor misclassifications,
    adds a one-cell-side vertical penalty (18 m) to the planar border distance.
    """
    if pred_cell == true_cell:
        return 0.0
    planar = CELL_RECT[pred_cell].distance_to(true_xy[0], true_xy[1])
    if CELL_FLOOR[pred_cell] != CELL_FLOOR[true_cell]:
        return float((planar * planar + CELL_SIDE_M * CELL_SIDE_M) ** 0.5)
    return float(planar)
