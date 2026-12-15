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
   `mkdir -p logs && sbatch scripts/cluster/repro_chain.sbatch 0 19` (the two bases),
   then the reduced stage B (80 runs, design log 2026-12-15):
   `sbatch scripts/cluster/repro_chain.sbatch scripts/cluster/stage_b_tasks.txt`. `repro_array.sbatch` is for
   a QOS that allows many submitted jobs.

What each variant changes: `python scripts/cluster/repro_deviations.py --list`.
