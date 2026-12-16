"""How far the true communities drift over time (design log, 2026-12-16: NMI fall).

For each snapshot t, NMI between the true labels at t and (a) at t-1, (b) at the first
snapshot, on the nodes present in both. (b) is what a method that never updates a node
would score on surviving nodes. If (b) falls like the runs' NMI (0.99 -> 0.34), the fall
reflects real membership change that selective updating does not keep up with.

    python scripts/cluster/truth_drift.py data/birthdeath_paper/seed1
"""

import sys
from pathlib import Path

from dgc.data.loaders import load_birthdeath
from dgc.metrics import partition as pm


def common_nmi(a: dict, b: dict) -> tuple[float, int]:
    nodes = a.keys() & b.keys()
    return pm.nmi({n: a[n] for n in nodes}, {n: b[n] for n in nodes}), len(nodes)


def main() -> None:
    path = Path(sys.argv[1])
    snapshots, ann = load_birthdeath(path, 100000, 0, include_unassigned=True)
    labels = [ann.labels[s.t] for s in snapshots]
    print("t  labelled  vs_previous  vs_first  common_with_first  communities")
    for t, lab in enumerate(labels):
        prev = f"{common_nmi(labels[t - 1], lab)[0]:.3f}" if t else "  -  "
        first, n_common = common_nmi(labels[0], lab)
        print(
            f"{t}  {len(lab):8d}  {prev:>11}  {first:8.3f}  {n_common:17d}"
            f"  {len(set(lab.values())):11d}"
        )


if __name__ == "__main__":
    main()
