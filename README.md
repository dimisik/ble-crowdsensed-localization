# Crowd-Assisted Unsupervised BLE Localization (`blegmm`)

Reconstructed Python implementation of the localization, EM training, mobility tracking, and edge-to-cloud traffic analysis framework for:

> **Unsupervised Crowd-Assisted Learning Enabling Location-Aware Facilities**  
> Dimitrios Sikeridis, Bhaskar Prasad Rimal, Ioannis Papapanagiotou, and Michael Devetsikiotis  
> *IEEE Internet of Things Journal*, Vol. 5, No. 6, pp. 4699–4713, Dec. 2018 · DOI: [10.1109/JIOT.2018.2810808](https://doi.org/10.1109/JIOT.2018.2810808) · [IEEE Xplore](https://ieeexplore.ieee.org/document/8305452)  
> Full Crowd Dataset (~783 MB): [dimisik/BLEBeacon-Dataset](https://github.com/dimisik/BLEBeacon-Dataset) · [IEEE DataPort (CRAWDAD unm/blebeacon)](https://ieee-dataport.org/open-access/crawdad-unmblebeacon)

---

## Architecture & Paper-to-Code Mapping

| Module / Data | Paper Section | Role |
| :--- | :--- | :--- |
| `src/blegmm/topology.py` | Sec. II-A, IV-A, Fig. 4 | 15 virtual `18 m × 18 m` cells across 3 floors of NCSU EB-II, 25 localization RPis mapped to virtual cells, dense (30) & sparse (15) scanner sets |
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

```bash
# 1. Automated tests run out of the box (no large dataset download needed)
pytest -v
cd edge_infra && go test -v ./... && cd ..

# 2. Optional: clone the full 18.7M-row trial dataset (~783 MB) to run all suites
git clone https://github.com/dimisik/BLEBeacon-Dataset ../BLEBeacon-Dataset

# Run all suites (traffic + GMM training + mobility + focused tests)
python -m blegmm.cli all --dataset "../BLEBeacon-Dataset" --out outputs

# Or run individual suites:
python -m blegmm.cli traffic  --dataset "../BLEBeacon-Dataset" --out outputs
python -m blegmm.cli train    --dataset "../BLEBeacon-Dataset" --out outputs
python -m blegmm.cli mobility --dataset "../BLEBeacon-Dataset" --out outputs
python -m blegmm.cli focused  --dataset "../BLEBeacon-Dataset" --out outputs

# Evaluate GMMs using the extracted 25 s stationary focused test CSV:
python -m blegmm.cli train --dataset "../BLEBeacon-Dataset" --test-csv data/focused_tests/labeled_stationary_25s.csv --out outputs
```

*(Ensure `src` is on `PYTHONPATH` or run `pip install -e .` inside a Python 3.11+ virtual environment with `numpy`, `pandas`, `scipy`, `matplotlib`, and `pytest`.)*

Generated artifacts in `outputs/`:
- `fig_daily_and_cell_load.png` (cf. Fig. 5)
- `fig_deployment_E.png` (cf. Fig. 11)
- `fig_hourly_and_projection.png` & `hourly_traffic.csv` (cf. Fig. 12)
- `fig_gmm_eval.png` & `gmm_results.json` (cf. Figs. 6b, 7a, Table I)
- `fig_mobility.png` & `mobility_results.json` (recorded focused-test paths, GMM vs. max-RSSI; cf. Fig. 10b)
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
- **Real Ground-Truth Focused Tests (`blegmm focused`):**
  - **Walking Trajectories (Sec. V-E, Fig. 9b):** Normalized Levenshtein Distance follows the paper's U-shaped decision-period trade-off (`0.420` at `5 s` → minimum `0.270` at `15 s` → `0.392` at `25 s`), where short windows suffer from RSSI noise and longer windows skip intermediate cell transitions.
  - **Stationary Interior & Desk Validation:** Unsupervised GMM achieves **100%** (`38/38`) in Auditorium 1025 (`Test 10`, Cell 6), **95.7%** (`45/47`) at the Floor 3 West desk (`Test 7`, Cell 12), and **80%–100%** across Floor 2 timed stops (`Test 5`, Cells 8/10/11).

---

## Topology & Geometry Notes

- **Sparse vs. Dense Scanner Sets:** The paper defines 15 scanners for the sparse case without listing their IDs (`SPARSE_RPIS` selects one representative localization RPi per cell).
- **Virtual Cell Coordinates:** Cell coordinates and scanner assignments in `topology.py` match the 3-floor testbed layout in the paper and the scanner map in [BLEBeacon-Dataset](https://github.com/dimisik/BLEBeacon-Dataset).

---

## Citation

```bibtex
@article{sikeridis2018unsupervised,
  author  = {Sikeridis, Dimitrios and Rimal, Bhaskar Prasad and Papapanagiotou, Ioannis and Devetsikiotis, Michael},
  title   = {Unsupervised Crowd-Assisted Learning Enabling Location-Aware Facilities},
  journal = {IEEE Internet of Things Journal},
  year    = {2018},
  volume  = {5},
  number  = {6},
  pages   = {4699--4713},
  doi     = {10.1109/JIOT.2018.2810808}
}
```
