"""Check generated Birth-Death data against the paper's Appendix C before using it.

The data are read through the same loader and settings the study uses
(`load_birthdeath(..., include_unassigned=True)`), so every statistic is over the node
set the method actually processes: every edge-file node plus community members with no
edges (isolated, degree 0).

Per snapshot: nodes, isolated nodes, share of nodes with a community (coverage), number
of communities, community size range, mean and maximum degree, and realised mixing (the
mean share of a labelled node's edges that leave its community). Per step: communities
born and died, each as a share of the communities alive at the previous snapshot.

Targets (Appendix C): 30K nodes, 10 snapshots, average degree 100, maximum degree 200,
40-60 communities, mixing 0.2, and 5% of communities removed and 5% generated per step.
Every tolerance is applied to each snapshot (and each transition), not to sequence
averages; the script prints "Flags: none" only if every snapshot meets every target.

    python scripts/cluster/check_birthdeath.py data/birthdeath_paper/seed1 [more dirs]
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from dgc.data.loaders import load_birthdeath

ALL_COMMUNITIES = 100000  # more than exist, as in repro_deviations.py


def check(directory: Path) -> pd.DataFrame:
    snapshots, ann = load_birthdeath(directory, ALL_COMMUNITIES, seed=1, include_unassigned=True)
    born = Counter(e.t for e in ann.events if e.kind == "birth")
    died = Counter(e.t for e in ann.events if e.kind == "death")
    rows = []
    for snap in snapshots:
        label = ann.labels[snap.t]
        deg = Counter()
        out = Counter()
        for u, v in snap.edges:
            deg[u] += 1
            deg[v] += 1
            leaves = label.get(u, -1) != label.get(v, -2)
            out[u] += leaves
            out[v] += leaves
        degrees = np.array([deg[n] for n in snap.nodes])
        mixing = [out[n] / deg[n] for n in snap.nodes if n in label and deg[n]]
        sizes = Counter(label.values())
        prev = ann.labels.get(snap.t - 1)
        alive_before = len(set(prev.values())) if prev else 0
        rows.append(
            {
                "t": snap.t,
                "nodes": len(snap.nodes),
                "isolated": int((degrees == 0).sum()),
                "coverage": len(label) / len(snap.nodes),
                "communities": len(sizes),
                "size_min": min(sizes.values()),
                "size_max": max(sizes.values()),
                "deg_mean": float(degrees.mean()),
                "deg_max": int(degrees.max()),
                "mixing": float(np.mean(mixing)) if mixing else np.nan,
                "born": born[snap.t] if alive_before else 0,
                "died": died[snap.t] if alive_before else 0,
                "birth_rate": born[snap.t] / alive_before if alive_before else np.nan,
                "death_rate": died[snap.t] / alive_before if alive_before else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _steps(mask: pd.Series, table: pd.DataFrame) -> str:
    return ", ".join(f"t={t}" for t in table.t[mask])


def flags(table: pd.DataFrame, nodes: int, snapshots: int) -> list[str]:
    """Departures from Appendix C, checked per snapshot (and per transition for events),
    so a sequence average cannot hide a bad snapshot. Each flag names the time steps.

    Tolerances are our screening choices, not the paper's: node count within 2%,
    coverage at least 95%, 40-60 communities, mean degree within 10 of 100, maximum
    degree at most 200, mixing finite and within 0.03 of 0.2, and each transition's
    birth and death rates each within 3-7% (2 or 3 events at ~50 communities give
    4-6%). The first snapshot has no transition, so its rates are undefined, not checked.
    """
    out = []
    if len(table) != snapshots:
        out.append(f"{len(table)} snapshots, target {snapshots}")
    checks = {
        f"node count off {nodes} by more than 2%": (table.nodes - nodes).abs() > 0.02 * nodes,
        "coverage below 95%": table.coverage < 0.95,
        "communities outside 40-60": ~table.communities.between(40, 60),
        "mean degree not within 10 of 100": ~(table.deg_mean - 100).abs().le(10),
        "max degree above 200": table.deg_max > 200,
        # NaN compares False, so a missing mixing value fails this check.
        "mixing missing or not within 0.03 of 0.2": ~(table.mixing - 0.2).abs().le(0.03),
    }
    later = table.t > table.t.min()  # snapshots with a transition from t-1
    for kind in ("birth", "death"):
        rate = table[f"{kind}_rate"]
        checks[f"{kind} rate missing or outside 3-7%"] = later & ~rate.between(0.03, 0.07)
    for what, bad in checks.items():
        if bad.any():
            out.append(f"{what} at {_steps(bad, table)}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", nargs="+", type=Path)
    parser.add_argument("--nodes", type=int, default=30000)
    parser.add_argument("--snapshots", type=int, default=10)
    args = parser.parse_args()
    bad = False
    for d in args.dirs:
        table = check(d)
        print(f"\n{d}")
        print(table.round(3).to_string(index=False))
        print(
            f"Mean birth rate {table.birth_rate.dropna().mean():.1%}, "
            f"death rate {table.death_rate.dropna().mean():.1%} (paper: 5% each)"
        )
        found = flags(table, args.nodes, args.snapshots)
        print("Flags:", "; ".join(found) if found else "none")
        bad |= bool(found)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
