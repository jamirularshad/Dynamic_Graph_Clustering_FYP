"""How far the true communities drift over time (design log, 2026-12-16: NMI fall).

For each snapshot t, NMI between the true labels at t and (a) at t-1, (b) at the first
snapshot, on the nodes present in both. (b) is what a method that never updates a node
would score on surviving nodes. If (b) falls like the runs' NMI (0.99 -> 0.34), the fall
reflects real membership change that selective updating does not keep up with.

    python scripts/cluster/truth_drift.py data/birthdeath_paper/seed1
"""

import argparse
import math
from pathlib import Path

from dgc.data.loaders import load_birthdeath
from dgc.metrics import partition as pm


def common_nmi(a: dict, b: dict) -> tuple[float, int]:
    nodes = a.keys() & b.keys()
    return pm.nmi({n: a[n] for n in nodes}, {n: b[n] for n in nodes}), len(nodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--mu", type=float, default=0.16)
    args = parser.parse_args()
    if not 0 <= args.mu <= 1:
        parser.error("--mu must be between 0 and 1")
    snapshots, ann = load_birthdeath(args.path, 100000, 0, include_unassigned=True)
    labels = [ann.labels[s.t] for s in snapshots]
    print(
        "t  labelled  vs_previous  vs_first  common_with_first  communities"
        "  common_labelled  movers  slots  missed_budget"
    )
    for t, lab in enumerate(labels):
        prev = f"{common_nmi(labels[t - 1], lab)[0]:.3f}" if t else "  -  "
        first, n_common = common_nmi(labels[0], lab)
        counts = "  -  -  -  -"
        if t:
            common = lab.keys() & labels[t - 1].keys()
            movers = sum(lab[n] != labels[t - 1][n] for n in common)
            nodes = snapshots[t].nodes
            eligible = len(nodes & snapshots[t - 1].nodes)
            slots = min(math.ceil(args.mu * len(nodes)), eligible)
            counts = f"  {len(common):15d}  {movers:6d}  {slots:5d}  {max(0, movers - slots):13d}"
        print(
            f"{t}  {len(lab):8d}  {prev:>11}  {first:8.3f}  {n_common:17d}"
            f"  {len(set(lab.values())):11d}{counts}"
        )


if __name__ == "__main__":
    main()
