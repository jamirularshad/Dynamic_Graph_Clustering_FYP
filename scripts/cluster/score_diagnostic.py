"""Compare Eq. 14 rankings on shared Birth-Death frames, skipping factorisation."""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from repro_deviations import OURS
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from dgc.data.loaders import load_birthdeath
from dgc.methods.backend import to_host
from dgc.methods.dygmf import DyGMFConfig, DyGMFCore, frame_scores


def compare(snapshots, annotations, core, outputs):
    prev = core._frame(snapshots[0], None)
    cur = core._frame(snapshots[1], prev)
    for i in range(1, min(outputs, len(snapshots))):
        ahead = core._frame(snapshots[i + 1], cur) if i + 1 < len(snapshots) else None
        before, after = annotations.labels[prev.t], annotations.labels[cur.t]
        eligible = np.isin(cur.nodes, prev.nodes)
        ids = cur.nodes[eligible]
        known = np.array([n in before and n in after for n in ids], dtype=bool)
        moved = np.array([before.get(n) != after.get(n) for n in ids], dtype=bool) & known
        degree = np.bincount(np.concatenate((cur.u, cur.v)), minlength=len(cur.nodes))[eligible]
        budget = math.ceil(core.cfg.mu * len(cur.nodes))
        for mode in ("original", "topology", "shift", "pmi", "random"):
            if mode == "random":
                scores = core._rng(cur.t, "score").random(len(cur.nodes))
            else:
                scores = to_host(frame_scores(prev, cur, ahead, mode, core.lean))
            scores = scores[eligible]
            # Unlabelled nodes compete for slots as in the experiment. Compute AP
            # only where both reference labels are known.
            selected = np.lexsort((ids, -scores))[:budget]
            hits = moved[selected].sum()
            yield {
                "t": cur.t,
                "mode": mode,
                "movers": moved.sum(),
                "slots": len(selected),
                "precision": hits / len(selected) if len(selected) else np.nan,
                "recall": hits / moved.sum() if moved.any() else np.nan,
                "AP_labelled": average_precision_score(moved[known], scores[known])
                if moved.any()
                else np.nan,
                "degree_rho": spearmanr(degree, scores).statistic
                if len(ids) and np.ptp(degree) and np.ptp(scores)
                else np.nan,
            }
        prev, cur = cur, ahead


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--outputs", type=int, default=3)
    parser.add_argument("--backend", choices=["numpy", "cupy"], default="cupy")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    snapshots, annotations = load_birthdeath(args.path, 100000, 0, include_unassigned=True)
    if min(args.outputs, len(snapshots)) < 2:
        parser.error("at least two snapshots are required")
    params = {k: v for k, v in OURS.items() if k != "k_mode"}
    params.update(backend=args.backend, lean_memory=True)
    core = DyGMFCore(DyGMFConfig(**params), seed=args.seed)
    rows = pd.DataFrame(compare(snapshots, annotations, core, args.outputs))
    print(rows.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
