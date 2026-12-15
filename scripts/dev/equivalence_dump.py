"""Check that a code change leaves default DyG-MF results unchanged (design log, 2026-12-15).

Dumps labels, updated and selected nodes, and diagnostics (everything except timings)
for six configurations, including one that hits Eq. 6's iteration cap. Run it once
against a checkout of the baseline commit and once against the working tree, then
compare; diagnostics added after the baseline are ignored.

    git worktree add --detach /tmp/base c316d85
    PYTHONPATH=/tmp/base/src python scripts/dev/equivalence_dump.py before.json
    PYTHONPATH=src python scripts/dev/equivalence_dump.py after.json
    python scripts/dev/equivalence_dump.py --compare before.json after.json
"""

import json
import sys

NEW_DIAGNOSTICS = ("n_promoted_static", "n_psi_estimated", "centre_loop_capped")
CONFIGS = {
    "lookahead_eq14_elbow": {"r": 10, "n_iter": 40, "k_max": 8},
    "lookahead_eq14_s3": {"r": 10, "n_iter": 40, "k_max": 8, "s": 3, "pmi_window": 1},
    "causal_profile_absolute": {
        "r": 10,
        "n_iter": 40,
        "k_max": 8,
        "scorer": "profile",
        "budget": "absolute",
        "budget_tau": 0.05,
    },
    "causal_combined_fixed": {"r": 10, "n_iter": 30, "k_max": 8, "scorer": "combined"},
    "causal_random": {"r": 10, "n_iter": 30, "k_max": 8, "scorer": "random", "mu": 0.3},
    "lookahead_capped_centres": {"r": 10, "n_iter": 30, "k_max": 8, "kmeans_iter": 1},
}


def result_dict(res) -> dict:
    return {
        "labels": sorted(res.labels.items()),
        "updated": sorted(res.updated_nodes),
        "selected": sorted(res.selected),
        "diagnostics": {k: repr(v) for k, v in sorted(res.diagnostics.items())},
    }


def dump(path: str) -> None:
    from dgc.data.synthetic import ScheduledEvent, SyntheticConfig, generate
    from dgc.methods import dygmf as D
    from dgc.methods.lookahead import LookaheadAdapter

    data = SyntheticConfig(
        5, 30, 6, 0.35, 0.02, 0.02, [ScheduledEvent(2, "merge"), ScheduledEvent(4, "split")]
    )
    snapshots, _ = generate(data, seed=2)
    out = {}
    for name, params in CONFIGS.items():
        cfg = D.DyGMFConfig(**params)
        if name.startswith("lookahead"):
            adapter = LookaheadAdapter(D.DyGMFCore(cfg, seed=3))
            rows = [result_dict(d.result) for s in snapshots if (d := adapter.step(s))]
            last = adapter.finish()
            assert last is not None
            rows.append(result_dict(last.result))
        else:
            method = D.CausalDyGMF(cfg, seed=3)
            rows = [result_dict(method.step(s)) for s in snapshots]
        out[name] = rows
    with open(path, "w") as f:
        json.dump(out, f, indent=0, sort_keys=True)


def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if k not in NEW_DIAGNOSTICS}
    if isinstance(d, list):
        return [strip(x) for x in d]
    return d


def compare(before: str, after: str) -> bool:
    with open(before) as f:
        a = json.load(f)
    with open(after) as f:
        b = json.load(f)
    ok = True
    for name in a:
        same = strip(a[name]) == strip(b[name])
        ok &= same
        print(f"{name:26s} identical: {same}")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    dump(sys.argv[1])
