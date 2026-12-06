"""Command-line interface for the reconstructed IEEE IoT-J 2018 codebase."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import DEFAULT_DATASET_DIR, clean, load_rssi
from .experiments import run_all, run_gmm_experiments, run_mobility_experiments, run_traffic_experiments
from .focused_tests import DEFAULT_FOCUSED_DIR, evaluate_focused_tests


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="blegmm",
        description="Unsupervised Crowd-Assisted BLE Localization & Traffic Analysis (Sikeridis et al., IEEE IoT-J 2018).",
    )
    parser.add_argument(
        "command",
        choices=["traffic", "train", "mobility", "focused", "all"],
        help="Experiment suite to execute.",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR, help="Path to BLEBeacon-Dataset directory.")
    parser.add_argument("--focused-dir", type=Path, default=DEFAULT_FOCUSED_DIR, help="Path to translated focused-tests directory.")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory for figures and JSON/CSV.")
    parser.add_argument("--test-csv", type=Path, default=None, help="Optional labeled test CSV (columns: cell,c1..c15).")

    args = parser.parse_args(argv)

    if args.command == "all":
        res = run_all(args.dataset, args.out, test_csv=args.test_csv)
    else:
        data = clean(load_rssi(args.dataset))
        if args.command == "traffic":
            res = run_traffic_experiments(data, args.out)
        elif args.command == "train":
            res = run_gmm_experiments(data, args.out, test_csv=args.test_csv)
        elif args.command == "focused":
            res = evaluate_focused_tests(data, args.out, focused_dir=args.focused_dir)
        else:
            res = run_mobility_experiments(data, args.out, focused_dir=args.focused_dir)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
