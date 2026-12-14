#!/usr/bin/env bash
# SLURM array for the paper-printed study (scripts/cluster/repro_deviations.py).
# FILL IN the partition / account / GPU lines from the CCDS GPU cluster's own guide;
# the values below are placeholders. Size --time from gpu_smoke.py's estimate.
#
#   python scripts/cluster/repro_deviations.py --list      # 180 tasks -> --array=0-179
#   mkdir -p logs        # BEFORE sbatch: SLURM opens --output before the job starts
#   sbatch scripts/cluster/repro_array.sbatch
#SBATCH --job-name=dygmf-repro
#SBATCH --array=0-179%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/repro_%A_%a.out
##SBATCH --partition=FILL_IN
##SBATCH --account=FILL_IN
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.12  # the venv was built on this module (system python is 3.9)
module load "${CUDA_MODULE:-cuda}"  # CuPy uses the cluster's CUDA libraries
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/cluster/repro_deviations.py --task "$SLURM_ARRAY_TASK_ID"
