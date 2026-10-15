"""Diagnostic: why the adaptive gain over fixed 5% weakened between the Week 4b test
(oracle k, seeds 201-220) and the confirmation (elbow k, seeds 301-320).

Full factorial on the same sequences, paired by seed (protocol: design log,
2026-10-15, "Oracle/causal k diagnostic"):
  policy  fixed 5%, fixed 6%, absolute (tau_0.01 = 0.1087, the same under both k modes)
  k mode  oracle, elbow
  seeds   101-110 (validation), 201-220 (Week 4b test), 301-320 (confirmation test)

All three seed sets have been inspected before, so this is diagnosis, not
confirmation. Oracle k is diagnostic only.

  python scripts/diag_kmode.py run --jobs 8
  python scripts/diag_kmode.py report
"""

import argparse
import json

import numpy as np
import pandas as pd
from e4b import REPORTS, RESULTS, command, paired, run_all
from e4b_confirm import tau

SEED_SETS = {"val": range(101, 111), "test4b": range(201, 221), "confirm": range(301, 321)}
K_MODES = ("oracle", "elbow")
TRUE_K = 10  # e4b_mixed.yaml: fixed population of 10 communities


def policies() -> dict[str, dict]:
    return {
        "mu0.05": {"budget": "fixed", "mu": 0.05},
        "mu0.06": {"budget": "fixed", "mu": 0.06},
        "absolute": {"budget": "absolute", "budget_tau": tau()},
    }


def commands() -> list[list[str]]:
    out = []
    for k_mode in K_MODES:
        for policy, params in policies().items():
            for seeds in SEED_SETS.values():
                for seed in seeds:
                    name = f"diag_{k_mode}_{policy}"
                    out.append(command("x", name, params | {"k_mode": k_mode}, seed))
    return out


def load() -> pd.DataFrame:
    frames = []
    for run_dir in sorted(RESULTS.glob("e4b_x_diag_*/*")):
        if not (run_dir / "summary.json").exists():
            continue
        manifest = json.loads((run_dir / "manifest.json").read_text())
        _, k_mode, policy = manifest["config"]["name"].removeprefix("e4b_x_").split("_", 2)
        frame = pd.read_csv(run_dir / "per_snapshot.csv")
        frame["k_mode"], frame["policy"] = k_mode, policy
        frame["seed"] = manifest["seeds"]["graph_seed"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def seed_set(seed: int) -> str:
    return next(name for name, seeds in SEED_SETS.items() if seed in seeds)


def per_run(snapshots: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (k_mode, policy, seed), g in snapshots.groupby(["k_mode", "policy", "seed"]):
        g = g.sort_values("t")
        change = g["true_change"].fillna(0).to_numpy() > 0
        window = change.copy()
        for lag in (1, 2):
            window[lag:] |= change[:-lag]
        later = g[g["t"] >= 1]
        k_err = (g["k"] - TRUE_K).abs()
        rows.append(
            {
                "k_mode": k_mode,
                "policy": policy,
                "seed": seed,
                "seed_set": seed_set(seed),
                "nmi": g["nmi"].mean(),
                "ari": g["ari"].mean(),
                "nmi_burst": g.loc[window, "nmi"].mean(),
                "nmi_quiet": g.loc[~window, "nmi"].mean(),
                "updates": later["n_updated"].sum(),
                "selected": later["n_selected"].sum(),
                "landmark_only": later["n_landmark_only"].sum(),
                "k_mean": g["k"].mean(),
                "k_abs_err": k_err.mean(),
                "k_wrong_frac": (k_err > 0).mean(),
                "n_bursts": int(change.sum()),
            }
        )
    return pd.DataFrame(rows)


def contrasts(runs: pd.DataFrame) -> pd.DataFrame:
    """Paired contrasts within each seed set: one factor varies, the other is held."""
    rows = []

    def add(group: pd.DataFrame, a: str, b: str, factor: str, held: str, sset: str) -> None:
        for column in ("nmi", "nmi_burst"):
            row = paired(group, a, b, column)
            rows.append(row | {"factor": factor, "held": held, "seed_set": sset})

    for sset in [*SEED_SETS, "all"]:
        scope = runs if sset == "all" else runs[runs["seed_set"] == sset]
        for k_mode in K_MODES:
            g = scope[scope["k_mode"] == k_mode]
            add(g, "mu0.06", "mu0.05", "budget 6% vs 5%", k_mode, sset)
            add(g, "absolute", "mu0.05", "absolute vs 5%", k_mode, sset)
            add(g, "absolute", "mu0.06", "absolute vs 6%", k_mode, sset)
        for policy in policies():
            g = scope[scope["policy"] == policy].copy()
            g["policy"] = g["k_mode"]
            add(g, "elbow", "oracle", "elbow vs oracle k", policy, sset)
    return pd.DataFrame(rows)


def report() -> None:
    runs = per_run(load())
    runs.round(5).to_csv(REPORTS / "diag_kmode_runs.csv", index=False)
    cols = ["nmi", "nmi_burst", "updates", "selected", "k_mean", "k_abs_err", "k_wrong_frac"]
    cells = runs.groupby(["seed_set", "k_mode", "policy"])[cols].mean()
    cells.round(4).to_csv(REPORTS / "diag_kmode_cells.csv")
    table = contrasts(runs)
    table.round(4).to_csv(REPORTS / "diag_kmode_contrasts.csv", index=False)
    elbow = runs[runs["k_mode"] == "elbow"]
    # Does the elbow k error track the oracle-to-elbow NMI loss, sequence by sequence?
    oracle = runs[runs["k_mode"] == "oracle"].set_index(["policy", "seed"])["nmi"]
    loss = elbow.set_index(["policy", "seed"])
    loss = loss.assign(nmi_loss=oracle.loc[loss.index] - loss["nmi"])
    corr = loss.groupby("policy")[["k_abs_err", "nmi_loss", "n_bursts"]].corr(method="spearman")
    corr.round(3).to_csv(REPORTS / "diag_kmode_kerror_corr.csv")
    pd.set_option("display.width", 200)
    print(cells.round(4).to_string())
    print()
    show = table[table["metric"] == "nmi"]
    show = show[["seed_set", "factor", "held", "n", "mean_diff", "ci_low", "ci_high", "work_ratio"]]
    print(show.round(4).to_string(index=False))
    print()
    print(corr.round(3).to_string())
    print(
        "\nseed-set burst counts:", runs.groupby("seed_set")["n_bursts"].mean().round(2).to_dict()
    )
    print("elbow k values seen:", sorted(np.unique(load().query("k_mode == 'elbow'")["k"])))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run", "report"])
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "run":
        run_all(commands(), args.jobs)
    else:
        report()


if __name__ == "__main__":
    main()
