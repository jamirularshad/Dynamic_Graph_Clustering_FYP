#!/usr/bin/env bash
# SLURM array for the paper-printed study (scripts/cluster/repro_deviations.py).
# The cluster's default partition (UGGPU-TC1, Tesla V100 32 GB) needs no partition or
# account line. --time: the pilot (job 76279, first 3 snapshots at 30K) estimated
# 158 min (printed) and 139 min (ours) for 10 snapshots; 5 h is about 1.9x that.
#
#   python scripts/cluster/repro_deviations.py --list      # 180 tasks -> --array=0-179
#   mkdir -p logs        # BEFORE sbatch: SLURM opens --output before the job starts
#   sbatch --array=0-19%4 scripts/cluster/repro_array.sbatch     # stage A: the two bases
#   sbatch --array=20-179%4 scripts/cluster/repro_array.sbatch   # stage B: the rest
#SBATCH --job-name=dygmf-repro
#SBATCH --array=0-179%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/repro_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.12  # the venv was built on this module (system python is 3.9)
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/cluster/repro_deviations.py --task "$SLURM_ARRAY_TASK_ID"
