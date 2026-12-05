# Crowd-Assisted Unsupervised BLE Localization (`blegmm`)

Reconstructed Python implementation of the localization, EM training, mobility tracking, and edge-to-cloud traffic analysis framework for:

> D. Sikeridis, B. P. Rimal, I. Papapanagiotou, and M. Devetsikiotis,  
> **"Unsupervised Crowd-Assisted Learning Enabling Location-Aware Facilities,"**  
> *IEEE Internet of Things Journal*, Vol. 5, No. 6, pp. 4699–4713, Dec. 2018.  
> Paper LaTeX source: `../latex/IoT_Journal_PBS_2017.tex` · Crowd Dataset: `../BLEBeacon-Dataset` ([IEEE DataPort](https://ieee-dataport.org/open-access/crawdad-unmblebeacon))

---

## Architecture & Paper-to-Code Mapping

| Module / Data | Paper Section | Role |
| :--- | :--- | :--- |
| `src/blegmm/topology.py` | Sec. II-A, IV-A, Fig. 4 | 15 virtual `18 m × 18 m` cells across 3 floors of NCSU EB-II, 25 localization RPis mapped from `floors.pdf` + `BLEBeacon Dataset_v2.pdf`, dense (30) & sparse (15) scanner sets |
| `src/blegmm/data.py` | Sec. IV-C | Reads & caches all 10 `RSSI Report_part*.csv` files (`18.67M` raw rows → `18.58M` cleaned trial rows across active crowd participants, excluding `> -30 dBm` RSSI glitches, stray tags, and the 14 focused-test beacons) |
| `src/blegmm/features.py` | Sec. IV-C, V-A | Vectorized decision-window aggregation (`5 s` / `15 s` / `25 s`), per-RPi mean → per-cell max across co-located RPis, `-115 dBm` noise-floor imputation, feature subsets (`15` / `9` / `7`), multi-day `3K/day` sampling |
| `src/blegmm/gmm.py` | Sec. II-B/C, III-B/C, IV-C, Alg. 1 | Natural-log propagation initialization (`P_d0 = -64.63 dBm`, `α = 0.8891`, `μ_cc = -60 dBm`, cross-floor `-115 dBm`, `σ² = 5.45`), Naive Bayes (diagonal) GMM EM supporting unsupervised, semi-supervised & supervised modes, and deterministic max-RSSI baseline |
| `src/blegmm/metrics.py` | Sec. V, V-E/F | OvA & multi-class Accuracy, Precision, Recall, Metric Normalized Levenshtein Distance, and Euclidean border distance error |
| `src/blegmm/traffic.py` | Sec. IV-C, VI (Figs. 5, 11, 12) | Daily load, weekday per-cell load, simultaneous reception multiplicity `E` PMF/CDF, and weekday hourly traffic model validation |
| `src/blegmm/focused_tests.py` | Sec. V, V-E/F | Evaluates crowd-trained GMMs and deterministic max-RSSI against real labeled ground truth from Tests 1–14 |
| `data/focused_tests/` | Sec. V | Translated non-PII ground-truth labels (`focused_tests_manifest.json`), `beacon_ids.csv`, `rssi_focused_tests.csv` (`26,143` packets), `in_out_focused_tests.csv`, and exported `labeled_stationary_25s.csv` (`187` windows) |
| `edge_infra/` | Sec. IV-A, Fig. 3, `arXiv:1802.08782` | Clean-room, zero-dependency Go 1.16 implementation of the 3-tier Raspberry Pi scanner, MQTT v3.1.1 broker/client, cloud collector/HTTP API, and CRAWDAD-compatible CSV sink |

See [edge_infra/README.md](edge_infra/README.md) for Go tests, live simulation, and Raspberry Pi ARMv7 cross-compilation.

---

## Quickstart

From `ble beacon/code`:

```bash
# Run automated unit tests
.venv\Scripts\pytest.exe -v

# Run all suites (traffic + GMM training + mobility + real focused tests)
.venv\Scripts\python.exe -m blegmm.cli all --dataset "..\BLEBeacon-Dataset" --out outputs

# Or run individual suites:
.venv\Scripts\python.exe -m blegmm.cli traffic  --dataset "..\BLEBeacon-Dataset" --out outputs
.venv\Scripts\python.exe -m blegmm.cli train    --dataset "..\BLEBeacon-Dataset" --out outputs
.venv\Scripts\python.exe -m blegmm.cli mobility --dataset "..\BLEBeacon-Dataset" --out outputs
.venv\Scripts\python.exe -m blegmm.cli focused  --dataset "..\BLEBeacon-Dataset" --out outputs

# Evaluate GMMs using the extracted real 25 s stationary test CSV:
.venv\Scripts\python.exe -m blegmm.cli train --dataset "..\BLEBeacon-Dataset" --test-csv data\focused_tests\labeled_stationary_25s.csv --out outputs
```

Generated artifacts in `outputs/`:
- `fig_daily_and_cell_load.png` (cf. Fig. 5)
- `fig_deployment_E.png` (cf. Fig. 11)
- `fig_hourly_and_projection.png` & `hourly_traffic.csv` (cf. Fig. 12)
- `fig_gmm_eval.png` & `gmm_results.json` (cf. Figs. 6b, 7a, Table I)
- `fig_mobility.png` & `mobility_results.json` (cf. Fig. 10b, Table II)
- `fig_focused_real_eval.png` & `focused_test_results.json` (real Tests 1–14 ground-truth evaluation)

---

## Verified Results on `BLEBeacon-Dataset` + `data/focused_tests/`

### 1. Section VI Real-Data Traffic & Multiplicity `E` (`18,583,603` cleaned rows, `33` days)

| Metric | Paper (Sec. VI) | Reconstructed (`blegmm traffic`) |
| :--- | :---: | :---: |
| Sparse (`15 RPis`): packets heard by `E=1` scanner | `55%` | `56.40%` |
| Sparse (`15 RPis`): packets heard by `E=2` scanners | `28%` | `29.16%` |
| Dense (`30 RPis`): packets heard by `E=1` scanner | `27%` | `29.89%` |
| Dense (`30 RPis`): packets heard by `E=2` scanners | `29%` | `33.98%` |
| Mean multiplicity `E[E]` (Sparse / Dense) | — | `1.651` / `2.392` msgs/packet |
| Weekday hourly capacity fit RMSE | — | `2,105.0` msgs/hr (peaks `~71K`) |

*(CSV timestamps are UTC; EDT = UTC−4, so peak weekday campus activity occurs around `17–19` UTC.)*

### 2. Crowd-Trained GMM Accuracy (`blegmm train`) & Real Focused Tests (`blegmm focused`)

- **15-cell Reference Benchmark (`blegmm train`):** Unsupervised 10-day (`30K`) EM converges cleanly (`5 s`: `81.8%`, `15 s`: `90.1%`, `25 s`: `89.8%`, `15 s`/`25 s` outperforming Deterministic Max-RSSI at `60.0%`), drops under feature reduction (`9` features: `51.8%`, `7` features: `31.6%`), and improves with uniform constructed samples (`94.2%`) or `30%` labeled data (`95.9%`). Fixed propagation initialization outperforms previous-day warm-start across 10 days (matching Fig. 7a).
- **Real Ground-Truth Focused Tests 1–14 (`blegmm focused`, `187` 25 s stationary windows across 9 cells + 9 walking paths):**
  - **Stationary overall:** Unsupervised GMM achieves `50.4%` (`5 s`), `56.1%` (`15 s`), `55.1%` (`25 s`), `55.6%` (`25 s` 5-fold semi-supervised) vs Deterministic Max-RSSI `56.6%–58.8%`. In Auditorium 1025 (`Test 10`, Cell 6), Unsupervised GMM reaches **38/38 (100%)** vs `16/38` (`42%`) for Deterministic Max-RSSI; Floor 3 Desk (`Test 7`, Cell 12) reaches `45/47` (`95.7%`). Purely unsupervised crowd training still shifts sparse neighboring cells (Tests 8–9/11) toward adjacent high-traffic Cell 6 due to non-uniform occupant dwell distribution in the public dataset.
  - **Real Walking Trajectories (Tests 1–7, 12–13):** `15 s` minimizes path Normalized Levenshtein Distance for both methods (`0.2696` Unsupervised GMM, `0.0688` Deterministic Max-RSSI), confirming the Section V-E trade-off between RSSI noise at `5 s` and skipped cell transitions at `25 s`.

---

## Remaining Notes on Reconstructed Artifacts

1. **Public Dataset Labels:** Only the 14 focused tests in `data/focused_tests/` carry real physical ground-truth logs (covering 9 of the 15 cells); full 15-cell stationary scoring in `blegmm train` therefore uses a calibrated 15-cell synthetic test set unless `--test-csv` is supplied.
2. **Exact 15-scanner Sparse Subset & Geometry:** The paper specifies 15 scanners without listing their IDs (`SPARSE_RPIS` selects one representative localization RPi per cell), and `floors.pdf` omitted RPi labels, which were recovered by aligning `floors.pdf` with Fig. 1 of `BLEBeacon Dataset_v2.pdf`.
