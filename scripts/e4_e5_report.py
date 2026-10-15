"""E4 table, E4 timeline figure and first E5 curves from saved e4e5_* runs.

Usage: python scripts/e4_e5_report.py [--results results] [--reports reports]
Writes reports/e4_regimes.csv, reports/e5_curves.csv and two figures under
reports/figures/. Per-run values are aggregated over snapshots t >= 1 first, then
averaged across seeds.

- `selected`: score-chosen nodes (actual budget) as a share of active nodes.
- `updated`: all recomputed nodes (selected, mandatory and freed landmark rows).
- `cum_updates`: node updates summed over t >= 1 (a node counts once per snapshot).
- `on_change` / `on_quiet`: mean `selected` at steps with and without true change;
  their gap is the budget's response to change.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REGIMES = ("stable", "noise", "gradual", "abrupt")
POLICIES = {
    "mu0.16": "fixed 16% (DyG-MF)",
    "median_mad": "median/MAD",
    "past_calibrated": "past-calibrated",
    "absolute": "absolute (tau, alpha 0.01)",
    "mu1.0": "full update",
}
FRACTIONS = ("mu0.05", "mu0.10", "mu0.16", "mu0.25", "mu0.50", "mu1.0")


def load(results: Path) -> pd.DataFrame:
    """One row per (run, snapshot) for every e4e5_* run."""
    frames = []
    for run_dir in sorted(results.glob("e4e5_*/*")):
        if not (run_dir / "summary.json").exists():
            continue
        manifest = json.loads((run_dir / "manifest.json").read_text())
        _, regime, policy = manifest["config"]["name"].split("_", 2)
        frame = pd.read_csv(run_dir / "per_snapshot.csv")
        frame["regime"], frame["policy"] = regime, policy
        frame["seed"] = manifest["seeds"]["graph_seed"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def per_run(snapshots: pd.DataFrame) -> pd.DataFrame:
    later = snapshots[snapshots["t"] >= 1].copy()
    later["selected"] = later["actual_budget"] / later["n_active"]
    later["changed"] = later["true_change"] > 0
    rows = []
    for (regime, policy, seed), g in later.groupby(["regime", "policy", "seed"]):
        whole = snapshots[
            (snapshots["regime"] == regime)
            & (snapshots["policy"] == policy)
            & (snapshots["seed"] == seed)
        ]
        rows.append(
            {
                "regime": regime,
                "policy": policy,
                "seed": seed,
                "nmi": whole["nmi"].mean(),
                "nmi_min": whole["nmi"].min(),
                "selected": g["selected"].mean(),
                "updated": g["update_fraction"].mean(),
                "cum_updates": g["n_updated"].sum(),
                "on_change": g.loc[g["changed"], "selected"].mean(),
                "on_quiet": g.loc[~g["changed"], "selected"].mean(),
                "true_change": g["true_change"].mean(),
                "edge_churn": g["edge_churn"].mean(),
                "cap_exceptions": int(g["cap_exception"].astype(bool).sum()),
            }
        )
    return pd.DataFrame(rows)


def table(runs: pd.DataFrame, policies) -> pd.DataFrame:
    runs = runs[runs["policy"].isin(policies)]
    agg = runs.drop(columns="seed").groupby(["regime", "policy"]).agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    order = {r: i for i, r in enumerate(REGIMES)} | {p: i for i, p in enumerate(policies)}
    return agg.reset_index().sort_values(["regime", "policy"], key=lambda c: c.map(order))


def timeline_figure(snapshots: pd.DataFrame, out: Path, seed: int = 1) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.5), sharex=True)
    colours = {"mu0.16": "#9a6b2f", "median_mad": "#7a5ba6", "past_calibrated": "#2a6fb0"}
    for col, regime in enumerate(REGIMES):
        g = snapshots[(snapshots["regime"] == regime) & (snapshots["seed"] == seed)]
        top, bottom = axes[0, col], axes[1, col]
        truth = g[g["policy"] == "mu0.16"].sort_values("t")
        top.bar(truth["t"], truth["true_change"], color="#cccccc", label="true change")
        for policy, colour in colours.items():
            p = g[(g["policy"] == policy) & (g["t"] >= 1)].sort_values("t")
            frac = p["actual_budget"] / p["n_active"]
            top.plot(p["t"], frac, "-o", ms=3, color=colour, label=POLICIES[policy])
            raw = p["raw_candidates"] / p["n_active"]
            if policy != "mu0.16":
                top.plot(p["t"], raw, ":", color=colour, lw=1)
        for policy, colour in (colours | {"mu1.0": "#555555"}).items():
            p = g[g["policy"] == policy].sort_values("t")
            bottom.plot(p["t"], p["nmi"], "-o", ms=3, color=colour, label=POLICIES[policy])
        top.set_title(regime)
        top.set_ylim(0, 0.65)
        bottom.set_ylim(0.85, 1.005)
        bottom.set_xlabel("snapshot t")
    axes[0, 0].set_ylabel("share of active nodes\n(solid actual, dotted raw)")
    axes[1, 0].set_ylabel("NMI")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    axes[1, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"E4 budget timelines (seed {seed}, community-profile score)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def curves_figure(runs: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    mean = runs.groupby(["regime", "policy"])[["cum_updates", "nmi"]].mean().reset_index()
    for ax, regime in zip(axes, REGIMES, strict=True):
        g = mean[mean["regime"] == regime]
        fixed = g[g["policy"].isin(FRACTIONS)].sort_values("cum_updates")
        ax.plot(fixed["cum_updates"], fixed["nmi"], "-o", color="#777777", label="fixed mu")
        for _, row in fixed.iterrows():
            ax.annotate(row["policy"][2:], (row["cum_updates"], row["nmi"]), fontsize=7)
        for policy, marker in (("median_mad", "s"), ("past_calibrated", "D")):
            p = g[g["policy"] == policy]
            ax.plot(p["cum_updates"], p["nmi"], marker, ms=8, label=POLICIES[policy])
        ax.set_title(regime)
        ax.set_xlabel("cumulative node updates (t >= 1)")
    axes[0].set_ylabel("mean NMI")
    axes[0].legend(fontsize=7)
    fig.suptitle("E5 first curves: quality against update work (3 seeds)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    snapshots = load(args.results)
    runs = per_run(snapshots)
    (args.reports / "figures").mkdir(parents=True, exist_ok=True)
    e4 = table(runs, list(POLICIES))
    e4.round(4).to_csv(args.reports / "e4_regimes.csv", index=False)
    e5 = table(runs, list(FRACTIONS) + ["median_mad", "past_calibrated", "absolute"])
    e5.round(4).to_csv(args.reports / "e5_curves.csv", index=False)
    timeline_figure(snapshots, args.reports / "figures" / "e4_timeline.png")
    curves_figure(runs, args.reports / "figures" / "e5_curves.png")
    cols = ["regime", "policy", "nmi_mean", "nmi_std", "selected_mean", "updated_mean"]
    cols += ["on_change_mean", "on_quiet_mean", "cum_updates_mean", "cap_exceptions_mean"]
    print(e4[cols].round(3).to_string(index=False))
    print()
    print(e5[["regime", "policy", "nmi_mean", "cum_updates_mean"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
