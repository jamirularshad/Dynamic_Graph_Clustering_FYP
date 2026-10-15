"""E4b: adaptive budgets on mixed-demand sequences, following the protocol in
docs/design_log.md (2026-10-13, Week 4b). Stages, run in order:

  python scripts/e4b.py validate   # grid on validation seeds 101-110
  python scripts/e4b.py select     # pre-declared rule -> reports/e4b_selection.json
  python scripts/e4b.py test       # fixed, full and selected settings on seeds 201-220
  python scripts/e4b.py replay     # random-timing control from the best setting's runs
  python scripts/e4b.py elbow      # robustness: fixed 10% and best setting, elbow k
  python scripts/e4b.py report     # tables in reports/, figure in reports/figures/

Runs go to results/e4b_<stage>_<policy>/; threads are pinned to one per run.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG = "configs/e4b_mixed.yaml"
VALIDATION, TEST = range(101, 111), range(201, 221)
RESULTS, REPORTS = Path("results"), Path("reports")
QUANTILES = (0.84, 0.90, 0.95)
ALPHAS = (0.01, 0.05, 0.10)
FIXED = {"mu0.05": 0.05, "mu0.10": 0.10, "mu0.16": 0.16}
TOLERANCE = 0.005


def taus() -> dict[float, float]:
    table = pd.read_csv(REPORTS / "e4b_tau_calibration.csv")
    table = table[table["alpha"] != "zero_frac"]
    return {float(a): float(t) for a, t in zip(table["alpha"], table["tau"], strict=True)}


def grid() -> dict[str, dict]:
    """Every validation policy: name -> method parameter overrides."""
    tau = taus()
    policies = {name: {"budget": "fixed", "mu": mu} for name, mu in FIXED.items()}
    for q in QUANTILES:
        policies[f"past_q{q}"] = {"budget": "past_calibrated", "budget_quantile": q}
    for a in ALPHAS:
        policies[f"abs_a{a}"] = {"budget": "absolute", "budget_tau": tau[a]}
        for q in QUANTILES:
            policies[f"pastabs_q{q}_a{a}"] = {
                "budget": "past_absolute",
                "budget_quantile": q,
                "budget_tau": tau[a],
            }
    return policies


def command(stage: str, policy: str, params: dict, seed: int, extra=()) -> list[str]:
    cmd = [sys.executable, "-m", "dgc.runner.run", CONFIG, "--out", str(RESULTS)]
    cmd += ["--graph-seed", str(seed), "--algo-seed", str(seed)]
    cmd += ["--name", f"e4b_{stage}_{policy}", *extra]
    for key, value in params.items():
        cmd += ["--param", f"{key}={json.dumps(value)}"]
    return cmd


def run_all(commands: list[list[str]], jobs: int) -> None:
    env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def one(cmd: list[str]) -> None:
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, commands))


def load(stage: str) -> pd.DataFrame:
    """One row per (policy, seed, snapshot)."""
    frames = []
    for run_dir in sorted(RESULTS.glob(f"e4b_{stage}_*/*")):
        if not (run_dir / "summary.json").exists():
            continue
        manifest = json.loads((run_dir / "manifest.json").read_text())
        frame = pd.read_csv(run_dir / "per_snapshot.csv")
        frame["policy"] = manifest["config"]["name"].removeprefix(f"e4b_{stage}_")
        frame["seed"] = manifest["seeds"]["graph_seed"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def per_run(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Sequence-level figures; burst windows are change steps plus the 2 after."""
    rows = []
    for (policy, seed), g in snapshots.groupby(["policy", "seed"]):
        g = g.sort_values("t")
        change = g["true_change"].fillna(0).to_numpy() > 0
        window = change.copy()
        for lag in (1, 2):
            window[lag:] |= change[:-lag]
        later = g[g["t"] >= 1]
        rows.append(
            {
                "policy": policy,
                "seed": seed,
                "nmi": g["nmi"].mean(),
                "nmi_burst": g.loc[window, "nmi"].mean(),
                "nmi_quiet": g.loc[~window, "nmi"].mean(),
                "updates": later["n_updated"].sum(),
                "selected": later["n_selected"].sum(),
                "landmark_only": later["n_landmark_only"].sum(),
                "sel_change": later.loc[change[g["t"] >= 1], "n_selected"].mean(),
                "sel_quiet": later.loc[~change[g["t"] >= 1], "n_selected"].mean(),
                "coord_cosine": later["coord_cosine"].mean(),
                "coord_cosine_matched": later["coord_cosine_matched"].mean(),
                "anchor_fraction": later["anchor_fraction"].mean(),
                "zero_frac": later["score_zero_frac"].mean(),
            }
        )
    return pd.DataFrame(rows)


def select() -> dict:
    runs = per_run(load("val"))
    means = runs.groupby("policy").mean(numeric_only=True)
    limit = means.loc["mu0.10", "updates"]
    chosen = {}
    for family, prefix in (("past", "past_q"), ("abs", "abs_a"), ("pastabs", "pastabs_")):
        candidates = means[means.index.str.startswith(prefix)]
        within = candidates[candidates["updates"] <= limit]
        pick = within["nmi"].idxmax() if len(within) else candidates["updates"].idxmin()
        chosen[family] = {"policy": pick, "qualified": bool(len(within))}
    best = max(chosen.values(), key=lambda c: means.loc[c["policy"], "nmi"])["policy"]
    selection = {"limit_updates": float(limit), "chosen": chosen, "best": best}
    (REPORTS / "e4b_selection.json").write_text(json.dumps(selection, indent=2))
    table = means[["nmi", "nmi_burst", "updates", "selected"]].sort_values("updates")
    table.round(4).to_csv(REPORTS / "e4b_validation.csv")
    print(table.round(4).to_string())
    print(json.dumps(selection, indent=2))
    return selection


def selection() -> dict:
    return json.loads((REPORTS / "e4b_selection.json").read_text())


def test_policies() -> dict[str, dict]:
    policies = grid()
    chosen = {c["policy"]: policies[c["policy"]] for c in selection()["chosen"].values()}
    fixed = {name: policies[name] for name in FIXED}
    return fixed | {"full": {"budget": "fixed", "mu": 1.0}} | chosen


def replay_commands() -> list[list[str]]:
    best = selection()["best"]
    params = grid()[best]
    snapshots = load("test")
    commands = []
    for seed in TEST:
        g = snapshots[(snapshots["policy"] == best) & (snapshots["seed"] == seed)]
        g = g[g["t"] >= 1].sort_values("t")
        counts = g["n_selected"].astype(int).to_numpy()
        permuted = np.random.default_rng([seed, 7]).permutation(counts)
        schedule = {int(t): int(c) for t, c in zip(g["t"], permuted, strict=True)}
        replay = params | {"budget": "replay", "budget_schedule": schedule}
        commands.append(command("test", "replay_" + best, replay, seed))
    return commands


def paired(runs: pd.DataFrame, policy: str, reference: str, column: str = "nmi") -> dict:
    a = runs[runs["policy"] == policy].set_index("seed")
    b = runs[runs["policy"] == reference].set_index("seed")
    seeds = a.index.intersection(b.index)
    diff = (a.loc[seeds, column] - b.loc[seeds, column]).to_numpy()
    n = len(diff)
    from scipy import stats

    half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
    return {
        "policy": policy,
        "reference": reference,
        "metric": column,
        "n": n,
        "mean_diff": diff.mean(),
        "ci_low": diff.mean() - half,
        "ci_high": diff.mean() + half,
        "sd_diff": diff.std(ddof=1),
        "work_ratio": a.loc[seeds, "updates"].mean() / b.loc[seeds, "updates"].mean(),
    }


def verdict(row: dict) -> str:
    if row["work_ratio"] < 1 and row["ci_low"] > -TOLERANCE:
        return "saves work"
    if row["work_ratio"] <= 1 and row["ci_low"] > 0:
        return "improves quality"
    if row["ci_high"] < -TOLERANCE:
        return "worse"
    return "inconclusive"


def report() -> None:
    runs = per_run(load("test"))
    summary = runs.groupby("policy").agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.drop(columns=["seed_mean", "seed_std"]).sort_values("updates_mean")
    summary.round(4).to_csv(REPORTS / "e4b_test.csv")
    adaptive = [c["policy"] for c in selection()["chosen"].values()]
    replay = [p for p in runs["policy"].unique() if p.startswith("replay_")]
    rows = []
    for policy in adaptive + replay:
        for reference in FIXED:
            for column in ("nmi", "nmi_burst"):
                row = paired(runs, policy, reference, column)
                row["verdict"] = verdict(row) if column == "nmi" else ""
                rows.append(row)
    for policy in replay:
        rows.append(paired(runs, selection()["best"], policy) | {"verdict": "timing effect"})
    comparisons = pd.DataFrame(rows)
    comparisons.round(4).to_csv(REPORTS / "e4b_paired.csv", index=False)
    cols = ["nmi_mean", "nmi_std", "nmi_burst_mean", "nmi_quiet_mean", "updates_mean"]
    cols += ["selected_mean", "landmark_only_mean", "sel_change_mean", "sel_quiet_mean"]
    print(summary[cols].round(4).to_string())
    print()
    print(comparisons.round(4).to_string(index=False))
    elbow_path = list(RESULTS.glob("e4b_elbow_*/*"))
    if elbow_path:
        elbow = per_run(load("elbow"))
        rows = [paired(elbow, selection()["best"], "mu0.10")]
        print("\nelbow k:")
        print(elbow.groupby("policy")[["nmi", "updates"]].mean().round(4).to_string())
        out = pd.DataFrame(rows)
        out.round(4).to_csv(REPORTS / "e4b_elbow.csv", index=False)
        print(out.round(4).to_string(index=False))
    diag = runs.groupby("policy")[
        ["coord_cosine", "coord_cosine_matched", "anchor_fraction", "zero_frac"]
    ].mean()
    diag.round(4).to_csv(REPORTS / "e4b_diagnostics.csv")
    print("\ndiagnostics:")
    print(diag.round(4).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["validate", "select", "test", "replay", "elbow", "report"]
    )
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "validate":
        cmds = [command("val", p, kw, s) for p, kw in grid().items() for s in VALIDATION]
        run_all(cmds, args.jobs)
    elif args.stage == "select":
        select()
    elif args.stage == "test":
        cmds = [command("test", p, kw, s) for p, kw in test_policies().items() for s in TEST]
        run_all(cmds, args.jobs)
    elif args.stage == "replay":
        run_all(replay_commands(), args.jobs)
    elif args.stage == "elbow":
        best = selection()["best"]
        policies = {"mu0.10": grid()["mu0.10"], best: grid()[best]}
        elbow = {"k_mode": "elbow"}
        cmds = [command("elbow", p, kw | elbow, s) for p, kw in policies.items() for s in TEST]
        run_all(cmds, args.jobs)
    else:
        report()


if __name__ == "__main__":
    main()
