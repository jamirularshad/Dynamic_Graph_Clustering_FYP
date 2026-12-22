#!/usr/bin/env bash
# One GPU job: rank the change scores on Birth-Death datasets, no factorisation.
# Runs the given dataset seeds one after another and writes
# results/score_diagnostic/seed<N>.csv for each. A seed whose CSV already exists is
# skipped, so if the job hits the time limit, submit the same command again to go on.
# Submit only while the chain is idle (2-job limit):
#   mkdir -p logs && sbatch scripts/cluster/score_diagnostic.sbatch 2 3 4 5
#SBATCH --job-name=dygmf-scores
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/scores_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
AUDIT=()
SUFFIX=""
if [[ ${1:-} == --audit ]]; then
  AUDIT=(--audit)
  SUFFIX="_audit"
  shift
fi
SEEDS=("${@:-1}")
module load python/3.12
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
git log --oneline -1
mkdir -p results/score_diagnostic
for SEED in "${SEEDS[@]}"; do
  OUT=results/score_diagnostic/seed${SEED}${SUFFIX}.csv
  if [[ -s $OUT ]]; then
    echo "seed $SEED: $OUT exists, skipped"
    continue
  fi
  echo "seed $SEED start $(date -Is)"
  # Write to a temporary file so a run cut off by the time limit leaves no partial CSV.
  python -u scripts/cluster/score_diagnostic.py "data/birthdeath_paper/seed$SEED" --outputs 3 "${AUDIT[@]}" >"$OUT.part"
  mv "$OUT.part" "$OUT"
  echo "seed $SEED end $(date -Is)"
  cat "$OUT"
done
