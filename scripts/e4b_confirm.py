"""Week 4b confirmation (design log, 2026-10-13, "Confirmation protocol"): the absolute
rule with causal (elbow) k against nearby fixed budgets, and against its own
random-timing replay. Stages, run in order:

  python scripts/calibrate_tau.py configs/e4b_mixed.yaml --k-mode elbow \\
      --csv reports/e4b_tau_calibration_elbow.csv
  python scripts/e4b_confirm.py validate   # seeds 101-110
  python scripts/e4b_confirm.py select     # comparator -> reports/e4b_confirm_selection.json
  python scripts/e4b_confirm.py test       # seeds 301-320
  python scripts/e4b_confirm.py replay     # 5 permutations per test sequence
  python scripts/e4b_confirm.py report
"""

import argparse
import json

import numpy as np
import pandas as pd
from e4b import REPORTS, command, load, paired, per_run, run_all, verdict

VALIDATION, TEST = range(101, 111), range(301, 321)
SWEEP = {"mu0.04": 0.04, "mu0.05": 0.05, "mu0.06": 0.06, "mu0.07": 0.07}
PERMUTATIONS = 5
ELBOW = {"k_mode": "elbow"}


def tau() -> float:
    table = pd.read_csv(REPORTS / "e4b_tau_calibration_elbow.csv")
    return float(table.loc[table["alpha"] == "0.01", "tau"].iloc[0])


def policies() -> dict[str, dict]:
    fixed = SWEEP | {"mu0.10": 0.10}
    out = {name: ELBOW | {"budget": "fixed", "mu": mu} for name, mu in fixed.items()}
    return out | {"absolute": ELBOW | {"budget": "absolute", "budget_tau": tau()}}


def select() -> dict:
    means = per_run(load("cval")).groupby("policy").mean(numeric_only=True)
    target = means.loc["absolute", "updates"]
    eligible = [p for p in SWEEP if means.loc[p, "updates"] >= target]
    comparator = min(eligible, key=lambda p: SWEEP[p]) if eligible else max(SWEEP, key=SWEEP.get)
    chosen = {"tau": tau(), "absolute_updates": float(target), "comparator": comparator}
    (REPORTS / "e4b_confirm_selection.json").write_text(json.dumps(chosen, indent=2))
    print(means[["nmi", "updates", "selected"]].sort_values("updates").round(4).to_string())
    print(json.dumps(chosen, indent=2))
    return chosen


def replay_commands() -> list[list[str]]:
    snapshots = load("ctest")
    commands = []
    for seed in TEST:
        g = snapshots[(snapshots["policy"] == "absolute") & (snapshots["seed"] == seed)]
        g = g[g["t"] >= 1].sort_values("t")
        counts = g["n_selected"].astype(int).to_numpy()
        for k in range(PERMUTATIONS):
            permuted = np.random.default_rng([seed, 11, k]).permutation(counts)
            schedule = {int(t): int(c) for t, c in zip(g["t"], permuted, strict=True)}
            params = policies()["absolute"] | {"budget": "replay", "budget_schedule": schedule}
            commands.append(command("ctest", f"replay{k}", params, seed))
    return commands


def report() -> None:
    chosen = json.loads((REPORTS / "e4b_confirm_selection.json").read_text())
    runs = per_run(load("ctest"))
    replays = runs[runs["policy"].str.startswith("replay")]
    averaged = replays.groupby("seed").mean(numeric_only=True).reset_index()
    averaged["policy"] = "replay_mean"
    runs = pd.concat([runs[~runs["policy"].str.startswith("replay")], averaged])
    summary = runs.groupby("policy")[["nmi", "nmi_burst", "updates", "selected"]].agg(
        ["mean", "std"]
    )
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.sort_values("updates_mean")
    summary.round(4).to_csv(REPORTS / "e4b_confirm_test.csv")
    rows = []
    for reference, role in ((chosen["comparator"], "primary"), ("mu0.10", "secondary")):
        for column in ("nmi", "nmi_burst"):
            row = paired(runs, "absolute", reference, column) | {"role": role}
            row["verdict"] = verdict(row) if column == "nmi" else ""
            rows.append(row)
    for column in ("nmi", "nmi_burst"):
        row = paired(runs, "absolute", "replay_mean", column)
        rows.append(row | {"role": "secondary", "verdict": "timing" if column == "nmi" else ""})
    comparisons = pd.DataFrame(rows)
    comparisons.round(4).to_csv(REPORTS / "e4b_confirm_paired.csv", index=False)
    print(summary.round(4).to_string())
    print()
    print(comparisons.round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    stages = ["validate", "select", "test", "replay", "report"]
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "validate":
        run_all(
            [command("cval", p, kw, s) for p, kw in policies().items() for s in VALIDATION],
            args.jobs,
        )
    elif args.stage == "select":
        select()
    elif args.stage == "test":
        comparator = json.loads((REPORTS / "e4b_confirm_selection.json").read_text())
        names = ["absolute", "mu0.10", comparator["comparator"]]
        run_all([command("ctest", p, policies()[p], s) for p in names for s in TEST], args.jobs)
    elif args.stage == "replay":
        run_all(replay_commands(), args.jobs)
    else:
        report()


if __name__ == "__main__":
    main()
