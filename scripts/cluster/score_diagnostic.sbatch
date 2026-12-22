#!/usr/bin/env bash
# One GPU job: rank the change scores on one Birth-Death dataset, no factorisation.
# Writes results/score_diagnostic/seed<N>.csv. Submit only while the chain is idle
# (2-job limit):  mkdir -p logs && sbatch scripts/cluster/score_diagnostic.sbatch 1
#SBATCH --job-name=dygmf-scores
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/scores_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
SEED=${1:-1}
module load python/3.12
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
git log --oneline -1
mkdir -p results/score_diagnostic
OUT=results/score_diagnostic/seed$SEED.csv
echo "start $(date -Is)"
python -u scripts/cluster/score_diagnostic.py "data/birthdeath_paper/seed$SEED" --outputs 3 >"$OUT"
echo "end $(date -Is)"
cat "$OUT"
