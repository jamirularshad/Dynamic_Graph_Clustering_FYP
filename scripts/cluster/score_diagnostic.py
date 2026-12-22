"""Compare change-score rankings on shared Birth-Death frames, skipping factorisation.

Label-free scores: Eq. 14 (original, its two terms, the PMI variant), the causal
community profile, degree and random. The profile uses the previous frame's
nearest-centre partition as its t-1 labels, standing in for the method's previous
output. `profile_truth` uses the t-1 reference labels instead: a diagnostic ceiling
for the profile, never a method."""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from audit_profile import audit_transition, raw_partitions
from audit_profile import profile_scores as independent_profile
from repro_deviations import OURS
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from dgc.data.loaders import load_birthdeath
from dgc.methods.backend import sqdist, to_host
from dgc.methods.dygmf import DyGMFConfig, DyGMFCore, frame_scores
from dgc.methods.dygmf import sparse_profile_scores as profile_scores


def centre_labels(frame, lean: bool) -> dict:
    """Each node's nearest centre at that frame: a label-free t-1 partition."""
    nearest = to_host(sqdist(frame.pmi, frame.centres, lean).argmin(axis=1))
    return dict(zip(frame.nodes.tolist(), nearest.tolist(), strict=True))


def truth_labels(reference: dict) -> tuple[dict, int]:
    ids = {c: i for i, c in enumerate(sorted(set(reference.values())))}
    return {n: ids[c] for n, c in reference.items()}, len(ids)


def compare(snapshots, annotations, core, outputs, audit=False):
    prev = core._frame(snapshots[0], None)
    cur = core._frame(snapshots[1], prev)
    for i in range(1, min(outputs, len(snapshots))):
        ahead = core._frame(snapshots[i + 1], cur) if i + 1 < len(snapshots) else None
        before, after = annotations.labels[prev.t], annotations.labels[cur.t]
        eligible = np.isin(cur.nodes, prev.nodes)
        ids = cur.nodes[eligible]
        known = np.array([n in before and n in after for n in ids], dtype=bool)
        moved = np.array([before.get(n) != after.get(n) for n in ids], dtype=bool) & known
        budget = math.ceil(core.cfg.mu * len(cur.nodes))
        full_degree = np.bincount(np.concatenate((cur.u, cur.v)), minlength=len(cur.nodes))
        past_prediction = centre_labels(prev, core.lean)
        modes = (
            "original",
            "topology",
            "shift",
            "pmi",
            "profile",
            "profile_truth",
            "degree",
            "random",
        )
        for mode in modes:
            if mode == "random":
                scores = core._rng(cur.t, "score").random(len(cur.nodes))
            elif mode == "degree":
                scores = full_degree.astype(float)
            elif mode == "profile":
                scores = profile_scores(prev, cur, past_prediction, prev.k)
                if audit:
                    independent, _ = independent_profile(
                        snapshots[i - 1], snapshots[i], cur.nodes, past_prediction
                    )
                    np.testing.assert_allclose(scores, independent, atol=1e-12, rtol=1e-12)
            elif mode == "profile_truth":
                labels, k = truth_labels(before)
                scores = profile_scores(prev, cur, labels, k)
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
                "degree_rho": spearmanr(full_degree[eligible], scores).statistic
                if len(ids) and np.ptp(full_degree[eligible]) and np.ptp(scores)
                else np.nan,
            }
        if audit:
            for row in audit_transition(
                snapshots[i - 1],
                snapshots[i],
                before,
                after,
                past_prediction,
                core.cfg.mu,
                core.seed,
            ):
                if row["mode"] in ("low_degree", "degree_change", "shuffled_profile"):
                    yield {k: v for k, v in row.items() if k != "hits"}
        prev, cur = cur, ahead


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--outputs", type=int, default=3)
    parser.add_argument("--backend", choices=["numpy", "cupy"], default="cupy")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--audit", action="store_true", help="independent scoring and controls")
    args = parser.parse_args()
    snapshots, annotations = load_birthdeath(args.path, 100000, 0, include_unassigned=True)
    if args.audit:
        raw = raw_partitions(args.path, "birthdeath")
        for prev, cur in zip(snapshots[:-1], snapshots[1:], strict=True):
            before, after = raw[prev.t], raw[cur.t]
            raw_movers = sum(before[n] != after[n] for n in before.keys() & after.keys())
            before, after = annotations.labels[prev.t], annotations.labels[cur.t]
            if raw_movers != sum(before[n] != after[n] for n in before.keys() & after.keys()):
                raise ValueError(f"t={cur.t}: mover counts disagree with raw community timeline")
    if min(args.outputs, len(snapshots)) < 2:
        parser.error("at least two snapshots are required")
    params = {k: v for k, v in OURS.items() if k != "k_mode"}
    params.update(backend=args.backend, lean_memory=True)
    core = DyGMFCore(DyGMFConfig(**params), seed=args.seed)
    rows = pd.DataFrame(compare(snapshots, annotations, core, args.outputs, audit=args.audit))
    print(rows.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
