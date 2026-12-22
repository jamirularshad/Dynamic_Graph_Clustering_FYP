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
from repro_deviations import OURS
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from dgc.data.loaders import load_birthdeath
from dgc.methods import scores as sc
from dgc.methods.backend import sqdist, to_host
from dgc.methods.dygmf import DyGMFConfig, DyGMFCore, frame_scores


def sparse_adj(frame, target: np.ndarray) -> sparse.csr_matrix:
    """Sparse 0/1 adjacency of `frame` on the `target` nodes (absent nodes dropped)."""
    pos = np.searchsorted(target, frame.nodes)
    inside = pos < len(target)
    present = np.zeros(len(frame.nodes), dtype=bool)
    present[inside] = target[pos[inside]] == frame.nodes[inside]
    where = np.where(present, pos, -1)
    uu, vv = where[frame.u], where[frame.v]
    keep = (uu >= 0) & (vv >= 0)
    rows = np.concatenate((uu[keep], vv[keep]))
    cols = np.concatenate((vv[keep], uu[keep]))
    n = len(target)
    adj = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return (adj > 0).astype(float)


def profile_scores(prev, cur, labels: dict, k: int) -> np.ndarray:
    """Causal community profile (`scores.community_profile`) on sparse matrices."""
    prev_labels = np.array([labels.get(int(x), sc.UNKNOWN) for x in cur.nodes])
    return sc.community_profile(
        sparse_adj(cur, cur.nodes), sparse_adj(prev, cur.nodes), prev_labels, k
    )


def centre_labels(frame, lean: bool) -> dict:
    """Each node's nearest centre at that frame: a label-free t-1 partition."""
    nearest = to_host(sqdist(frame.pmi, frame.centres, lean).argmin(axis=1))
    return dict(zip(frame.nodes.tolist(), nearest.tolist(), strict=True))


def truth_labels(reference: dict) -> tuple[dict, int]:
    ids = {c: i for i, c in enumerate(sorted(set(reference.values())))}
    return {n: ids[c] for n, c in reference.items()}, len(ids)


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
        budget = math.ceil(core.cfg.mu * len(cur.nodes))
        full_degree = np.bincount(np.concatenate((cur.u, cur.v)), minlength=len(cur.nodes))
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
                scores = profile_scores(prev, cur, centre_labels(prev, core.lean), prev.k)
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
