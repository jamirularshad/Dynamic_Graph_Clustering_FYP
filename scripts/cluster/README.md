# Running the paper-printed DyG-MF study on the GPU cluster

This is a paper-based reimplementation with documented interpretations, not an exact
reproduction: the paper gives no optimiser update rules, so ours are used throughout.
Order matters: each step checks the one before it.

1. **Set up** (once, on a login node):
   `module load python/3.12 && python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev,gpu]"`
   (the system Python is 3.9; on the CCDS TC1 cluster 3.12 comes from the module)
   then copy the DyG-MF repo into `external/DyG-MF` (it holds the generator binary).
2. **Generate the data** (CPU is enough): `scripts/cluster/gen_birthdeath_paper.sh`
   writes five 30K-node Birth-Death sequences to `data/birthdeath_paper/seed1..5`.
3. **Check the data**: `python scripts/cluster/check_birthdeath.py data/birthdeath_paper/seed*`
   reports realised communities, degrees, mixing, coverage and birth/death rate against
   Appendix C, over the same node set the method processes (it reads the data through
   the loader). Every tolerance is checked per snapshot (events per transition), and
   each flag names the time steps. It exits non-zero if anything is flagged. Fix
   departures with generator settings and realised graph statistics, never with
   clustering scores; if one can't be avoided, record it before any experiment and
   describe the benchmark as it really is.
4. **GPU pilot on one GPU**: `python scripts/cluster/gpu_smoke.py --data data/birthdeath_paper/seed1`
   Part 1 must PASS (GPU and CPU agree). Part 2 runs both bases (PRINTED and OURS) on
   3 snapshots, so an interior snapshot exercises the full t-1, t, t+1 lookahead. It
   prints per-snapshot time, a full-run estimate from the first, interior and last
   costs, how often Eq. 6's loop hit its cap, and GPU memory. Memory figures are
   estimates, not a measured peak, so choose a GPU with a margin. Set `--time` in
   `repro_array.sbatch` from the larger estimate, with a margin. **Submit the full array
   only after the pilot passes and the data checks are clean (or departures recorded).**
5. **Run the study** (180 runs: 18 variants x 5 datasets x 2 algorithm seeds). On the
   "normal" QOS (2 submitted jobs, 1 GPU, 6 h per user) use the self-chaining runner,
   which runs one task per job, one job at a time:
   `mkdir -p logs && sbatch scripts/cluster/repro_chain.sbatch scripts/cluster/stage_a_order.txt`
   (the two bases and three diagnostics),
   then the reduced stage B (80 runs, design log 2026-12-15):
   `sbatch scripts/cluster/repro_chain.sbatch scripts/cluster/stage_b_tasks.txt`. `repro_array.sbatch` is for
   a QOS that allows many submitted jobs.

What each variant changes: `python scripts/cluster/repro_deviations.py --list`.

## Round 4 NMI diagnostics

From the repository root, inspect existing runs and count membership changes on the CPU.

```bash
python scripts/cluster/selection_report.py results/repro_bd30k/ours/*/per_snapshot.csv
python scripts/cluster/truth_drift.py data/birthdeath_paper/seed1
```

A mover has a reference label at both snapshots and changes community identity.
New and returning nodes get mandatory updates outside the selected slots. Unlabelled
nodes compete for those slots. For M observed movers, S selected slots and H movers
selected, `n_missed_budget` is max(0, M − S) and `n_missed_ranking` is min(M, S) − H.
These measure coverage of known movers. Other nodes may also benefit from updates.

On a GPU allocation, compare the original score, its two terms, the PMI variant and
random selection using the same frames, without factorisation. The default evaluates
t1 and t2 using t0 through t3. Use `--backend numpy` for small CPU fixtures.

```bash
python scripts/cluster/score_diagnostic.py data/birthdeath_paper/seed1
```

The following pilots use dataset 1 and algorithm seed 101. Compare them with the
first three rows of task 10. Each produces t0–t2 with t3 as lookahead for t2.

| Task | Change from ours at μ = 0.16 |
| --- | --- |
| 200 | Use reference movers first, breaking ties and filling remaining slots by Eq. 14 then node ID. This supervised diagnostic is excluded from baseline comparisons. |
| 210 | Initialise dynamic landmarks from their previous embedding and reuse their previous context column when available. Keep them free to update. |
| 220 | Compute the centre-relative term on aligned PMI rows and retain adjacency for topology. Query all centre sets with the current row. |

The Stage A chain reads its task list at each job start and skips completed tasks.
Task 200 follows full-update controls 180 and 190. For an active chain using
`stage_a_order.txt`, pulling this schedule on the cluster is sufficient.
Tasks 210 and 220 are available separately after reviewing the oracle result.
For a longer pilot, set `lookahead_outputs` in a separate YAML run config or omit
it to evaluate the full sequence.

## Full causal profile pilot (23 December)

Task 230 uses the existing corrected factorisation at μ = 0.16 for all ten snapshots
of dataset 1, algorithm seed 101. The causal scorer uses the method's own previous
predicted partition and sparse host adjacency. It produces each output at its own
snapshot time. Compare with tasks 10 and 180 using the protocol in `docs/design_log.md`.
The causal runner prints per-snapshot progress and saves a final checkpoint; allow
disk space for the last dense PMI matrix as well as the result files.

Once the approved commit is on TC1 and the queue is clear, submit a single array task
(the `--array` option overrides the range in the batch script).

```bash
mkdir -p logs
sbatch --array=230 scripts/cluster/repro_array.sbatch
```

Leave Stage B and tasks 210/220 on hold pending this pilot.

## Independent reliability audit

After task 230 finishes, recompute its recorded NMI and profile selection from
its saved predictions and the raw graphs on CPU. The audit also checks the
raw timeline and compares against low-degree, degree-change and shuffled-
partition controls. Review the profile `hits` against `reported_hits`.

```bash
python scripts/cluster/audit_profile.py data/birthdeath_paper/seed1 results/repro_bd30k/ours_causal_profile/*
```

For an independent per-node check of the original diagnostic bench and the same
extra controls, the opt-in GPU job writes a separate `seed1_audit.csv` and leaves
the historical `seed1.csv` intact. Run after inspecting the full pilot if needed.

```bash
sbatch scripts/cluster/score_diagnostic.sbatch --audit 1
```

## Birth-30K confirmation (datasets 2–5)

The 23 December design-log protocol fixes 16 complete runs: causal profile,
causal Eq. 14, causal random and full updating on each of datasets 2–5 at
algorithm seed 101. The first three use μ = 0.16, the full reference μ = 1.
Review the task 230 manifest and audit, then complete the score-only job.
After approval and publication, with an empty GPU job queue and the approved
commit checked out on TC1, start the single confirmation chain:

```bash
mkdir -p logs
sbatch scripts/cluster/repro_chain.sbatch scripts/cluster/bd30k_confirmation_order.txt
```

Check `logs/chain/done`, `logs/chain/failed` and the job queue. Keep the separate
confirmation list fixed. The chain uses both submission slots; avoid running
another job alongside it. Hold tasks 210/220 and Stage B. Preserve each run's
manifest, CSV and predictions for the CPU audit.
