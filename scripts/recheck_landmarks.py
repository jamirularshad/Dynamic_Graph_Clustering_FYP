"""Recheck of the October budget conclusion with the promoted-landmark fix.

Protocol: design log, 2026-12-15, "Landmark-fix recheck" (fixed before running).
The October k-mode diagnostic (elbow k), with one added factor:
  promoted_landmarks  reinit (October behaviour), keep (the fix)
  policy              fixed 5%, fixed 6%, absolute (tau as in October)
  seeds               101-110, 201-220, 301-320, paired by seed

The reinit arm must first reproduce the October elbow-k runs exactly
(reports/diag_kmode_runs.csv); the report stops if it does not.

    python scripts/recheck_landmarks.py run --jobs 8
    python scripts/recheck_landmarks.py report
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd
from diag_kmode import SEED_SETS, policies
from e4b import REPORTS, RESULTS, command, run_all
from scipy import stats

MODES = ("reinit", "keep")
TIME_COLS = ("time_landmarks", "time_score", "time_cluster", "time_readout")


def commands() -> list[list[str]]:
    out = []
    # Interleaved, so both arms of a seed run under the same machine load.
    for seeds in SEED_SETS.values():
        for seed in seeds:
            for policy, params in policies().items():
                for mode in MODES:
                    extra = {"k_mode": "elbow", "promoted_landmarks": mode}
                    out.append(command("x", f"lmk_{mode}_{policy}", params | extra, seed))
    return out


def load() -> pd.DataFrame:
    rows = []
    for run_dir in sorted(RESULTS.glob("e4b_x_lmk_*/*")):
        if not (run_dir / "summary.json").exists():
            continue
        manifest = json.loads((run_dir / "manifest.json").read_text())
        _, mode, policy = manifest["config"]["name"].removeprefix("e4b_x_").split("_", 2)
        g = pd.read_csv(run_dir / "per_snapshot.csv").sort_values("t")
        later = g[g["t"] >= 1]
        rows.append(
            {
                "mode": mode,
                "policy": policy,
                "seed": manifest["seeds"]["graph_seed"],
                "nmi": g["nmi"].mean(),
                "updates": later["n_updated"].sum(),
                "selected": later["n_selected"].sum(),
                "landmark_only": later["n_landmark_only"].sum(),
                "psi_estimated": later["n_psi_estimated"].sum(),
                "time_cluster": later["time_cluster"].sum(),
                "time_total": later[list(TIME_COLS)].sum(axis=1).sum(),
            }
        )
    return pd.DataFrame(rows)


def reproduces_october(runs: pd.DataFrame) -> bool:
    """The reinit arm must equal the October elbow-k runs in every non-timing value."""
    october = pd.read_csv(REPORTS / "diag_kmode_runs.csv").query("k_mode == 'elbow'")
    october = october.set_index(["policy", "seed"])
    ours = runs[runs["mode"] == "reinit"].set_index(["policy", "seed"])
    common = ours.index.intersection(october.index)
    ok = len(common) == len(october) == len(ours)
    for col in ("updates", "selected", "landmark_only"):
        same = np.allclose(ours.loc[common, col], october.loc[common, col])
        ok &= same
        print(f"  {col:14s} identical to October: {same}")
    nmi_gap = (ours.loc[common, "nmi"].round(5) - october.loc[common, "nmi"]).abs().max()
    print(f"  nmi            max |diff| from October (5 d.p.): {nmi_gap:.1e}")
    print(f"  runs compared: {len(common)} of {len(october)} October elbow runs")
    return bool(ok and nmi_gap < 1e-5)


def contrast(runs, a_sel: dict, b_sel: dict, label: str) -> dict:
    a = runs.loc[(runs[list(a_sel)] == pd.Series(a_sel)).all(axis=1)].set_index("seed")
    b = runs.loc[(runs[list(b_sel)] == pd.Series(b_sel)).all(axis=1)].set_index("seed")
    seeds = a.index.intersection(b.index)
    a, b = a.loc[seeds], b.loc[seeds]
    diff = (a["nmi"] - b["nmi"]).to_numpy()
    half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    return {
        "contrast": label,
        "n": len(seeds),
        "d_nmi": diff.mean(),
        "ci_low": diff.mean() - half,
        "ci_high": diff.mean() + half,
        "row_ratio": a["updates"].mean() / b["updates"].mean(),
        "cluster_time_ratio": a["time_cluster"].sum() / b["time_cluster"].sum(),
        "total_time_ratio": a["time_total"].sum() / b["time_total"].sum(),
    }


def report() -> None:
    runs = load()
    print("Sanity check: reinit arm against the October runs")
    if not reproduces_october(runs):
        sys.exit("reinit arm does not reproduce October: no reading is valid")
    runs.round(6).to_csv(REPORTS / "recheck_landmarks_runs.csv", index=False)
    cols = ["nmi", "updates", "selected", "landmark_only", "psi_estimated", "time_cluster"]
    cells = runs.groupby(["mode", "policy"])[cols].mean()
    rows = []
    for policy in policies():
        rows.append(
            contrast(
                runs,
                {"mode": "keep", "policy": policy},
                {"mode": "reinit", "policy": policy},
                f"keep vs reinit, {policy}",
            )
        )
    for mode in MODES:
        for ref in ("mu0.06", "mu0.05"):
            rows.append(
                contrast(
                    runs,
                    {"mode": mode, "policy": "absolute"},
                    {"mode": mode, "policy": ref},
                    f"{mode}: absolute vs {ref}",
                )
            )
    table = pd.DataFrame(rows)
    table.round(4).to_csv(REPORTS / "recheck_landmarks_contrasts.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nPer-run means by arm (steps t >= 1; times in seconds)")
    print(cells.round(4).to_string())
    print("\nPaired contrasts over 50 sequences (95% t-intervals)")
    print(table.round(4).to_string(index=False))
    key = table.set_index("contrast").loc["keep: absolute vs mu0.06"]
    overturned = key["row_ratio"] <= 0.85 and key["ci_low"] > -0.005
    print(
        f"\nPre-declared rule (absolute vs fixed 6% under keep): row ratio "
        f"{key['row_ratio']:.3f} (<= 0.85?), NMI CI low {key['ci_low']:+.4f} (> -0.005?) "
        f"-> October dilution claim {'OVERTURNED' if overturned else 'STANDS'}"
    )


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
