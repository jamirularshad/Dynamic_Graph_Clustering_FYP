"""Isolated split diagnostic (feeds Week 6): is the post-split plateau a budget problem,
a selection problem, or a backbone problem? And does a causal density signal see it?

Usage: python scripts/split_diagnostic.py [--seeds 101-105] [--csv reports/split_diagnostic.csv]

Sequences: the E4 planted graphs (10 x 40, p = 0.9) over 10 snapshots with one event at
t = 4 (merge or split) or none (quiet). Policies: fixed 16%, 50%, 100%, and an offline
run that also forces the planted event's nodes to update at t = 4 (planted memberships
used by the diagnostic only, never by a deployable method).

Density signal, computed from current/past edges and the method's own t-1 labels: for
each predicted community C at t-1, its surviving nodes C* keep internal density d; the
relative drop r = max(d_{t-1} - d_t, 0) / max(d_{t-1}, eps). Reported: the largest r at
the event step and the largest r over quiet steps.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from dgc.data.synthetic import ScheduledEvent, SyntheticConfig, generate
from dgc.data.types import GraphSnapshot, Partition
from dgc.methods.dygmf import CausalDyGMF, DyGMFConfig, DyGMFCore
from dgc.metrics import partition as pm

EVENT_T = 4
BASE = SyntheticConfig(10, 40, 10, 0.25, 0.0068, edge_persistence=0.9)
METHOD = DyGMFConfig(r=20, n_iter=100, scorer="profile")


class ForcedCore(DyGMFCore):
    """Offline diagnostic: also marks `forced` nodes dynamic at snapshot `at`."""

    def __init__(self, config, seed, k_schedule, forced: set[int], at: int):
        super().__init__(config, seed, k_schedule)
        self.forced, self.at = forced, at

    def _dynamic_mask(self, frame, nxt):
        dynamic, selected = super()._dynamic_mask(frame, nxt)
        if frame.t == self.at:
            dynamic = dynamic | np.isin(frame.nodes, sorted(self.forced))
        return dynamic, selected


def density_drop(prev: GraphSnapshot, cur: GraphSnapshot, labels: Partition) -> float:
    """Largest relative internal-density drop over the t-1 predicted communities."""
    worst = 0.0
    for members in pm.communities(labels):
        alive = members & prev.nodes & cur.nodes
        if len(alive) < 2:
            continue
        pairs = len(alive) * (len(alive) - 1) / 2

        def density(snap: GraphSnapshot, alive=alive, pairs=pairs) -> float:
            return sum(1 for u, v in snap.edges if u in alive and v in alive) / pairs

        before, after = density(prev), density(cur)
        worst = max(worst, max(before - after, 0.0) / max(before, 1e-9))
    return worst


def run(kind: str, policy: str, seed: int) -> dict:
    events = [] if kind == "quiet" else [ScheduledEvent(EVENT_T, kind)]
    snapshots, ann = generate(replace(BASE, events=events), seed)
    k = {t: len(set(p.values())) for t, p in ann.labels.items()}
    mu = {"mu0.16": 0.16, "mu0.50": 0.5, "mu1.0": 1.0, "forced": 0.16}[policy]
    config = replace(METHOD, mu=mu)
    if policy == "forced" and events:
        event = next(e for e in ann.events if e.kind == kind)
        forced = set().union(*event.before, *event.after)
        method = CausalDyGMF(config, seed)
        method.core = ForcedCore(config, seed, k, forced, EVENT_T)
    else:
        method = CausalDyGMF(config, seed, k)
    nmi, drops, labels = {}, {}, None
    for snap in snapshots:
        if labels is not None:
            drops[snap.t] = density_drop(snapshots[snap.t - 1], snap, labels)
        labels = method.step(snap).labels
        nmi[snap.t] = pm.nmi(ann.labels[snap.t], labels)
    after = [nmi[t] for t in range(EVENT_T, len(snapshots))]
    quiet = [d for t, d in drops.items() if t != EVENT_T]
    return {
        "kind": kind,
        "policy": policy,
        "seed": seed,
        "nmi_before": np.mean([nmi[t] for t in range(EVENT_T)]),
        "nmi_after": np.mean(after),
        "nmi_end": nmi[len(snapshots) - 1],
        "drop_event": drops[EVENT_T],
        "drop_quiet_max": max(quiet),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="101-105")
    parser.add_argument("--csv", type=Path, default=Path("reports/split_diagnostic.csv"))
    args = parser.parse_args()
    low, _, high = args.seeds.partition("-")
    seeds = range(int(low), int(high or low) + 1)
    rows = [
        run(kind, policy, seed)
        for kind in ("split", "merge", "quiet")
        for policy in ("mu0.16", "mu0.50", "mu1.0", "forced")
        if not (kind == "quiet" and policy == "forced")
        for seed in seeds
    ]
    frame = pd.DataFrame(rows)
    table = frame.drop(columns="seed").groupby(["kind", "policy"]).mean().round(4)
    table.to_csv(args.csv)
    print(table.to_string())


if __name__ == "__main__":
    main()
