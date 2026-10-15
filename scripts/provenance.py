"""Result-provenance inventory: one row per results/<experiment>/ directory, read from
the run manifests alone. Writes reports/provenance.csv.

  python scripts/provenance.py

RNG scheme: manifests written since 2026-10-15 record `rng_scheme`. Older runs are
classified by date: the per-phase streams were introduced in Week 4b, before the first
e4b run (2026-10-13T04:47Z); runs before that drew every phase from one generator.
"""

import json
from pathlib import Path

import pandas as pd

RESULTS, REPORTS = Path("results"), Path("reports")
PER_PHASE_FROM = "2026-10-13T04:00"
# Reruns at this commit reproduced saved Week 4b and confirmation runs exactly
# (design log, 2026-10-15).
FROZEN_AT = "743a44a"


def classify(created: str, scheme: str | None) -> str:
    if scheme:
        return scheme
    return "per-phase-v1 (by date)" if created >= PER_PHASE_FROM else "shared generator"


def status(experiment: str, rng: str) -> str:
    if rng == "shared generator":
        return "rerun before reporting"
    if experiment.startswith("e4b_x_diag"):
        return "diagnostic"
    if experiment.startswith("e4b_ctest"):
        return "confirmation test (inspected)"
    if experiment.startswith(("e4b_val", "e4b_cval")):
        return "validation"
    if experiment.startswith("e4e5_"):
        return "exploratory (3 seeds)"
    return "valid (inspected test)"


def main() -> None:
    rows = []
    for exp in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
        manifests = [json.loads(m.read_text()) for m in exp.glob("*/manifest.json")]
        if not manifests:
            continue
        created = sorted(m["created_at"][:16] for m in manifests)
        commits = sorted({(m["code_commit"] or "")[:7] for m in manifests})
        params = manifests[0]["config"].get("method_params", {})
        scheme = manifests[0].get("rng_scheme")
        rng = classify(created[0], scheme)
        seeds = sorted(m["seeds"]["graph_seed"] for m in manifests)
        dirty = {m["code_dirty"] for m in manifests}
        reproduces = FROZEN_AT if rng.startswith("per-phase") and not scheme else ""
        rows.append(
            {
                "experiment": exp.name,
                "runs": len(manifests),
                "created_first": created[0],
                "created_last": created[-1],
                "code_commit": ",".join(commits),
                "code_dirty": ",".join(str(d) for d in sorted(dirty, key=str)),
                "worktree_sha256": manifests[0].get("worktree_sha256") or "",
                "reproduced_at": reproduces,
                "rng_scheme": rng,
                "method": manifests[0]["config"]["method"],
                "k_mode": params.get("k_mode", ""),
                "seeds": f"{seeds[0]}-{seeds[-1]}" if len(seeds) > 1 else str(seeds[0]),
                "dataset_hashes": len({m["dataset_hash"] for m in manifests}),
                "status": status(exp.name, rng),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(REPORTS / "provenance.csv", index=False)
    print(table.groupby(["rng_scheme", "status"])["runs"].agg(["count", "sum"]).to_string())


if __name__ == "__main__":
    main()
