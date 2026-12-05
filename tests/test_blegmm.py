from __future__ import annotations

import numpy as np

from blegmm.focused_tests import extract_stationary_test_set
from blegmm.gmm import NaiveBayesGMM, deterministic_predict_cells, init_propagation_params
from blegmm.metrics import normalized_levenshtein


def test_init_propagation_and_variance_floor() -> None:
    pi, mu, var = init_propagation_params()
    assert pi.shape == (15,) and np.isclose(pi.sum(), 1.0)
    assert mu.shape == (15, 15) and var.shape == (15, 15)
    assert np.all(np.diag(mu) == -60.0)
    # Cross-floor cells (floor 1 cell 1 vs floor 2 cell 8) are initialized to noise floor
    assert mu[0, 7] == -115.0
    assert np.all(var == 5.45)


def test_focused_stationary_extraction_and_gmm() -> None:
    X, y, meta = extract_stationary_test_set(window_s=25, export_csv=False)
    assert X.ndim == 2 and X.shape[1] == 15 and len(X) >= 40
    assert set(meta["cell"].unique()).issuperset({4, 5, 6, 7, 11, 12, 15})

    gmm = NaiveBayesGMM().fit(X, labels=y)
    preds = gmm.predict(X)
    det = deterministic_predict_cells(X) - 1
    assert float(np.mean(preds == y)) >= 0.85
    assert float(np.mean(det == y)) >= 0.5
    assert normalized_levenshtein([4, 3, 2, 1], [4, 3, 2, 1]) == 0.0
