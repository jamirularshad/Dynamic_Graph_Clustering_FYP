"""Independently audit a completed fixed-budget causal-profile Birth-Death run.

Uses its saved predictions, raw graph edges and reference labels. Recomputes
Jensen-Shannon divergence with SciPy and explicit edge counts, without calling
the clustering method or its score implementation. CPU only.

    python scripts/cluster/audit_profile.py data/birthdeath_paper/seed1 RUN_DIR
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import average_precision_score, normalized_mutual_info_score

from dgc.data.loaders import load_birthdeath, read_timeline
from dgc.data.types import GraphSnapshot
from dgc.runner.manifest import dataset_hash


def raw_partitions(path: Path, prefix: str) -> dict[int, dict[int, str]]:
    """Check timeline references and reject ambiguous memberships explicitly."""
    timeline = read_timeline(path / f"{prefix}.timeline")
    partitions = {}
    for t in sorted({step for spans in timeline.values() for step in spans}):
        lines = (path / f"{prefix}.t{t:02d}.comm").read_text().splitlines()
        claimed = [spans[t] for spans in timeline.values() if t in spans]
        if sorted(claimed) != list(range(1, len(lines) + 1)):
            raise ValueError(f"t={t - 1}: timeline does not cover each community line once")
        labels = {}
        for name, spans in timeline.items():
            if t in spans:
                for node in set(map(int, lines[spans[t] - 1].split())):
                    if node in labels:
                        raise ValueError(f"t={t - 1}: node {node} has multiple memberships")
                    labels[node] = name
        partitions[t - 1] = labels
    return partitions


def neighbour_counts(
    snap: GraphSnapshot, nodes: np.ndarray, buckets: np.ndarray, width: int
) -> np.ndarray:
    counts = np.zeros((len(nodes), width))
    index = {int(node): i for i, node in enumerate(nodes)}
    for u, v in snap.edges:
        if u in index and v in index:
            a, b = index[u], index[v]
            counts[a, buckets[b]] += 1
            counts[b, buckets[a]] += 1
    return counts


def profile_scores(prev, cur, nodes, labels):
    """Independent profile calculation on the current node index."""
    compact = {c: i for i, c in enumerate(sorted(set(labels.values())))}
    unknown = len(compact)
    buckets = np.array([compact[labels[n]] if n in labels else unknown for n in nodes])
    p, q = (neighbour_counts(snap, nodes, buckets, unknown + 2) for snap in (prev, cur))
    degrees = (p.sum(axis=1), q.sum(axis=1))
    p[degrees[0] == 0, -1] = 1
    q[degrees[1] == 0, -1] = 1
    return jensenshannon(p, q, axis=1, base=2) ** 2, degrees


def audit_transition(prev, cur, before, after, past_prediction, mu, seed):
    nodes = np.array(sorted(cur.nodes))
    eligible = np.isin(nodes, list(prev.nodes))
    ids = nodes[eligible]
    known = np.array([n in before and n in after for n in ids])
    moved = known & np.array([before.get(n) != after.get(n) for n in ids])
    slots = min(math.ceil(mu * len(nodes)), len(ids))
    profile, (old_degree, degree) = profile_scores(prev, cur, nodes, past_prediction)
    rng = np.random.default_rng([seed, cur.t])
    keys = sorted(past_prediction)
    shuffled = dict(zip(keys, rng.permutation([past_prediction[n] for n in keys]), strict=True))
    shuffled_profile, _ = profile_scores(prev, cur, nodes, shuffled)
    for mode, scores in (
        ("profile", profile),
        ("random", rng.random(len(nodes))),
        ("low_degree", -degree),
        ("high_degree", degree),
        ("degree_change", np.abs(degree - old_degree)),
        ("shuffled_profile", shuffled_profile),
    ):
        scores = scores[eligible]
        order = np.lexsort((ids, -scores))
        hits = int(moved[order[:slots]].sum())
        yield {
            "t": cur.t,
            "mode": mode,
            "movers": int(moved.sum()),
            "slots": slots,
            "hits": hits,
            "recall": hits / moved.sum() if moved.any() else np.nan,
            "precision": hits / slots if slots else np.nan,
            "AP_labelled": average_precision_score(moved[known], scores[known])
            if moved.any()
            else np.nan,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    config = manifest["config"]
    params, data = config["method_params"], config["data"]
    if (
        config["method"] != "dygmf_causal"
        or params.get("scorer") != "profile"
        or params.get("budget", "fixed") != "fixed"
        or params.get("k_mode", "elbow") != "elbow"
        or params.get("mover_oracle", False)
    ):
        raise ValueError("expected a label-free causal profile run with a fixed budget")
    prefix = data.get("prefix", "birthdeath")
    raw = raw_partitions(args.data, prefix)
    snaps, ann = load_birthdeath(
        args.data, data["n_communities"], config["graph_seed"], prefix, data["include_unassigned"]
    )
    if dataset_hash(snaps, ann) != manifest["dataset_hash"]:
        raise ValueError("dataset hash differs from the run manifest")
    labels = pd.read_parquet(args.run_dir / "labels.parquet")
    if labels.duplicated(["t", "node"]).any():
        raise ValueError("duplicate saved predictions")
    pred = {t: dict(zip(g.node, g.label, strict=True)) for t, g in labels.groupby("t")}
    reported = pd.read_csv(args.run_dir / "per_snapshot.csv").set_index("t")
    if set(pred) != {s.t for s in snaps} or set(reported.index) != set(pred):
        raise ValueError("incomplete or mismatched run outputs")
    rows = []
    for i, cur in enumerate(snaps):
        t = cur.t
        truth = ann.labels[t]
        if set(pred[t]) != cur.nodes:
            raise ValueError(f"t={t}: predictions do not cover the active nodes")
        nmi = normalized_mutual_info_score(list(truth.values()), [pred[t][n] for n in truth])
        if not np.isclose(nmi, reported.at[t, "nmi"], atol=1e-12, rtol=0):
            raise ValueError(f"t={t}: recalculated NMI differs from reported NMI")
        if i:
            prev = snaps[i - 1]
            raw_movers = sum(
                raw[t][n] != raw[prev.t][n] for n in raw[t].keys() & raw[prev.t].keys()
            )
            for row in audit_transition(
                prev,
                cur,
                ann.labels[prev.t],
                truth,
                pred[prev.t],
                params["mu"],
                config["algo_seed"],
            ):
                if row["movers"] != raw_movers or row["movers"] != reported.at[t, "n_changed"]:
                    raise ValueError(f"t={t}: mover counts disagree with raw community timeline")
                if row["slots"] != reported.at[t, "n_selected"]:
                    raise ValueError(f"t={t}: selected budget differs")
                row["nmi_recomputed"] = nmi
                # Report disagreement rather than hiding ties at the selection boundary.
                row["reported_hits"] = reported.at[t, "n_movers_selected"]
                rows.append(row)
    print(pd.DataFrame(rows).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
