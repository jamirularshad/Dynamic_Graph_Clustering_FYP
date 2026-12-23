"""Paper-printed configuration and a one-choice-at-a-time study (design log, 2026-12-14).

Each task is one (dataset seed, algorithm seed, variant) run of DyG-MF with the
published lookahead (Eq. 14 uses t+1) on a Birth-Death benchmark generated to the
paper's Appendix C (`scripts/cluster/gen_birthdeath_paper.sh`).

- "printed": every choice the paper prints, or our reading of it where the print is
  ambiguous. This is a paper-based reimplementation with documented interpretations,
  not an exact reproduction: the optimiser is ours, a heuristic alternating scheme with
  frozen-degree penalties (multiplicative updates, joint over subsets, fixed iteration
  count), since the paper gives no update rules.
- "ours": our documented choices.
- "printed_with_ours_X": printed, with only choice X changed to ours.
- "ours_with_printed_X": ours, with only choice X changed to the printed one.
  Both directions are run, so interactions between choices show up.

Both bases carry two bug fixes: `promoted_landmarks: keep` (a static node newly
selected as a landmark keeps its embedding) and `centre_distances: fresh` (landmarks are
chosen from distances to the final Eq. 6 centres even when the loop hits its cap).
Dataset and algorithm randomness are varied separately: DATA_SEEDS graphs, each run
with ALGO_SEEDS method seeds. The paper's
numbers (Table 2, Birth-30K: NMI 99.9, NF1 90.2, mean of five runs) are the comparison
point; its seeding protocol is not reported.

    python scripts/cluster/repro_deviations.py --list
    python scripts/cluster/repro_deviations.py --task $SLURM_ARRAY_TASK_ID

Results go to results/repro_bd30k/<variant>/<run_id>/ like any other run.
"""

import argparse
import tempfile
from pathlib import Path

import yaml

from dgc.runner.run import run

ROOT = Path(__file__).resolve().parents[2]
DATA_SEEDS = (1, 2, 3, 4, 5)
ALGO_SEEDS = (101, 102)

COMMON = {
    "k_mode": "elbow",  # section 5.5: number of clusters by the elbow method
    "k_min": 2,
    "k_max": 80,  # elbow range not reported; must exceed the 40-60 communities
    "landmark_fraction": 0.5,  # section 5, |U_t| = 0.5
    "mu": 0.16,  # section 5
    "lam": 0.2,  # section 5, Eq. 6
    "beta": 20.0,  # section 5, Eq. 16
    "s": 50,  # section 5 / 4.1, large graphs
    "n_iter": 100,  # not reported
    "scorer": "eq14",  # Eq. 14 with t+1 (lookahead adapter)
    "budget": "fixed",
    "eq10_form": "factors",  # Eq. 10 first line (C = P Phi, H = Psi Q)
    "promoted_landmarks": "keep",  # bug fix, both bases
    "centre_distances": "fresh",  # bug fix, both bases
    # Compute settings, not method choices.
    "backend": "cupy",
    "dtype": "float32",
    "kmeans_impl": "native",
}

# Choice -> (printed value(s), our value(s)). Each entry is changed as one unit.
CHOICES = {
    "pmi_window": ({"pmi_window": 1}, {"pmi_window": 2}),  # section 3 vs D1
    "centre_update": ({"centre_update": "printed"}, {"centre_update": "corrected"}),  # Eq. 7
    # Missing-history policy, separate from the formula: one lam for every node after the
    # first snapshot (literal print) vs lam = 0 for nodes absent at t-1 (ours).
    "absent_lambda": ({"absent_lambda": "global"}, {"absent_lambda": "zero"}),  # Eq. 6-7
    "readout": ({"readout": "argmax"}, {"readout": "kmeans"}),  # Eq. 2 vs D2
    "r": ({"r": 1000}, {"r": 80}),  # section 5 vs D2 (r = k_max)
    "p_init": ({"p_init": "random"}, {"p_init": "pmi"}),  # Fig. 8A vs D6
    "bcr_scope": ({"bcr_scope": "nonlandmarks"}, {"bcr_scope": "dynamic"}),  # section 4.1
}
PRINTED = COMMON | {k: v for printed, _ in CHOICES.values() for k, v in printed.items()}
OURS = COMMON | {k: v for _, ours in CHOICES.values() for k, v in ours.items()}

VARIANTS: dict[str, dict] = {
    "printed": PRINTED,
    "ours": OURS,
    **{f"printed_with_ours_{c}": PRINTED | ours for c, (_, ours) in CHOICES.items()},
    **{f"ours_with_printed_{c}": OURS | printed for c, (printed, _) in CHOICES.items()},
    # Hybrid diagnostic: Eq. 10's second line (which the paper prints as equal to the
    # first) for dynamic rows; static rows store only C, so they keep C Psi.
    "printed_eq10_m00_hybrid": PRINTED | {"eq10_form": "m00"},
    # Diagnostic only (ground-truth k): separates elbow error from everything else.
    "ours_oracle_k": OURS | {"k_mode": "oracle"},
}
STUDY = tuple(VARIANTS)  # the 18 study variants; diagnostics are appended after them
# Diagnostics for the NMI fall over time (design log, 2026-12-15). Appended last, so
# every study task keeps its index. mu = 1 updates every node at every snapshot: if the
# fall disappears, it comes from carrying static rows over between snapshots.
VARIANTS |= {
    "ours_mu1": OURS | {"mu": 1.0},
    "printed_mu1": PRINTED | {"mu": 1.0},
}
PILOTS = {
    "ours_mover_oracle": OURS | {"mover_oracle": True},
    "ours_warm": OURS | {"landmark_init": "warm"},
    "ours_pmi_shift": OURS | {"eq14_mode": "pmi"},
}
VARIANTS |= PILOTS
# Full-sequence causal pilot and matched confirmation controls. Appended after
# the three-output diagnostics, keeping the profile task IDs unchanged.
CAUSAL_VARIANTS = {
    "ours_causal_profile": OURS | {"scorer": "profile"},
    "ours_causal_eq14": OURS | {"scorer": "eq14"},
    "ours_causal_random": OURS | {"scorer": "random"},
}
VARIANTS |= CAUSAL_VARIANTS


def tasks() -> list[tuple[int, int, str]]:
    return [(d, a, v) for v in VARIANTS for d in DATA_SEEDS for a in ALGO_SEEDS]


def stage_b() -> list[int]:
    """Reduced stage B (design log, 2026-12-15): the 16 non-base variants, algorithm seed
    101 only, all five datasets. Ordered dataset by dataset, so stopping after datasets
    1-3 (48 runs) still leaves a complete, balanced design. Indices are into tasks(),
    which is unchanged, so stage A's task numbers stay valid."""
    index = {task: i for i, task in enumerate(tasks())}
    variants = [v for v in STUDY if v not in ("printed", "ours")]
    return [index[(d, ALGO_SEEDS[0], v)] for d in DATA_SEEDS for v in variants]


def config_for(data_seed: int, algo_seed: int, variant: str) -> dict:
    return {
        "name": f"repro_bd30k/{variant}",
        "method": "dygmf_causal" if variant in CAUSAL_VARIANTS else "dygmf_lookahead",
        "graph_seed": data_seed,
        "algo_seed": algo_seed,
        "tracker_threshold": 0.3,
        "event_tolerance": 1,
        "event_min_overlap": 0.5,
        "method_params": VARIANTS[variant],
        **({"lookahead_outputs": 3} if variant in PILOTS else {}),
        "data": {
            "source": "birthdeath",
            "path": f"data/birthdeath_paper/seed{data_seed}",
            "n_communities": 100000,  # more than exist: every community
            "include_unassigned": True,  # the method sees every node of the edge files
        },
    }


def describe(variant: str) -> str:
    params = VARIANTS[variant]
    base = PRINTED if variant.startswith("printed") else OURS
    diff = {k: v for k, v in params.items() if base.get(k) != v}
    return str(diff) if diff else "(base)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--task", type=int)
    parser.add_argument("--stage-b", action="store_true", help="print stage B task ids")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    all_tasks = tasks()
    if args.stage_b:
        print("\n".join(map(str, stage_b())))
        return
    if args.list or args.task is None:
        for v in VARIANTS:
            first = all_tasks.index((DATA_SEEDS[0], ALGO_SEEDS[0], v))
            suffix = " (3 outputs)" if v in PILOTS else " (causal)" if v in CAUSAL_VARIANTS else ""
            print(f"{first:3d}  {v:36s} {describe(v)}{suffix}")
        print(
            f"{len(VARIANTS)} variants x {len(DATA_SEEDS)} datasets x {len(ALGO_SEEDS)} "
            f"algorithm seeds = {len(all_tasks)} tasks; SLURM: --array=0-{len(all_tasks) - 1}"
        )
        return
    data_seed, algo_seed, variant = all_tasks[args.task]
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(config_for(data_seed, algo_seed, variant), f, sort_keys=False)
    print(run(Path(f.name), args.out, progress=True))


if __name__ == "__main__":
    main()
