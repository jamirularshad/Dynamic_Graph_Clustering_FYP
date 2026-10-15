"""Calibrate the absolute budget threshold tau on sequences without membership change.

Usage: python scripts/calibrate_tau.py CONFIG [--seeds 101-110] [--csv OUT]
Runs fixed-budget causal DyG-MF on CONFIG with bursts and moves disabled, pools the
selectable nodes' scores over t >= 1 and prints tau_alpha = Q_{1-alpha}.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from dgc.runner.config import build_data, build_method, load_config

ALPHAS = (0.01, 0.05, 0.10)


def seed_range(text: str) -> list[int]:
    low, _, high = text.partition("-")
    return list(range(int(low), int(high or low) + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--seeds", default="101-110")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--k-mode", default=None, help="override method k_mode (e.g. elbow)")
    args = parser.parse_args()
    base = load_config(args.config)
    quiet = replace(base.data, move_fraction=0.0, burst_start_prob=0.0, events=[])
    pooled = []
    for seed in seed_range(args.seeds):
        config = replace(base, data=quiet, graph_seed=seed, algo_seed=seed)
        params = config.method_params | {"budget": "fixed"}
        if args.k_mode:
            params["k_mode"] = args.k_mode
        config = replace(config, method_params=params)
        snapshots, annotations = build_data(config)
        method = build_method(config, annotations)
        for snapshot in snapshots:
            method.step(snapshot)  # pyright: ignore[reportAttributeAccessIssue]
            if snapshot.t >= 1:
                pooled.append(method.core.last_scores.copy())  # pyright: ignore
    scores = np.concatenate(pooled)
    rows = [{"alpha": a, "tau": float(np.quantile(scores, 1 - a))} for a in ALPHAS] + [
        {"alpha": "zero_frac", "tau": float((scores == 0).mean())}
    ]
    table = pd.DataFrame(rows)
    print(f"{len(scores)} scores from seeds {args.seeds}")
    print(table.to_string(index=False))
    if args.csv:
        table.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
