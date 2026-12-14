# Running the paper-printed DyG-MF study on the GPU cluster

This is a paper-based reimplementation with documented interpretations, not an exact
reproduction: the paper gives no optimiser update rules, so ours are used throughout.
Order matters: each step checks the one before it.

1. **Set up** (once, on a login node):
   `module load python/3.12 cuda/12.x && python3.12 -m venv .venv && source .venv/bin/activate`
   then `pip install -e . && pip install --no-deps cupy-cuda12x fastrlock`.
   Minimal on purpose: no dev tools, and no pip copies of the CUDA libraries; CuPy
   uses the cluster's CUDA module (NVRTC, cuBLAS, cuSOLVER). The system Python is 3.9.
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
5. **Run the study**: fill in the partition/account lines, then
   `mkdir -p logs && sbatch scripts/cluster/repro_array.sbatch`
   (180 runs: 18 variants x 5 datasets x 2 algorithm seeds).

What each variant changes: `python scripts/cluster/repro_deviations.py --list`.
