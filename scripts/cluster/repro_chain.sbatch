#!/usr/bin/env bash
# Self-chaining runner for the paper-printed study, for the "normal" QOS on CCDS TC1
# (at most 2 submitted jobs per user, 1 GPU per user, 6 h per job). An array does not
# fit: every array task counts as a submitted job. Instead, each job runs ONE task of
# repro_deviations.py and, first thing, queues its own successor (afterany), so one
# job runs and one waits: exactly the limit of 2.
#
#   mkdir -p logs && sbatch scripts/cluster/repro_chain.sbatch 0 19     # stage A: the two bases
#   sbatch scripts/cluster/repro_chain.sbatch scripts/cluster/stage_b_tasks.txt   # stage B, reduced
#   ls logs/chain/done | wc -l        # tasks finished
#   scancel -n dygmf-chain            # stop the chain
#
# Markers under logs/chain/: done/<task> on success, failed/<task> on a non-zero exit,
# attempts/<task> one line per start. A task with 2 starts and no marker (e.g. hit the
# 6 h limit twice) is skipped. Delete a marker to rerun that task. Arguments: FIRST LAST
# (a range of task ids), or one file of task ids, run in the file's order.
#SBATCH --job-name=dygmf-chain
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/chain_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
if [[ -f ${1:?task range FIRST LAST, or a file of task ids} ]]; then
  ARGS=("$1")
  LIST=$(cat "$1")
else
  ARGS=("$1" "${2:?last task}")
  LIST=$(seq "$1" "$2")
fi
STATE=logs/chain
mkdir -p "$STATE/done" "$STATE/failed" "$STATE/attempts"

next_task() {
  for i in $LIST; do
    [[ -e $STATE/done/$i || -e $STATE/failed/$i ]] && continue
    [[ -e $STATE/attempts/$i && $(wc -l <"$STATE/attempts/$i") -ge 2 ]] && continue
    echo "$i"
    return
  done
}

TASK=$(next_task)
if [[ -z $TASK ]]; then
  echo "chain ${ARGS[*]}: no task left"
  exit 0
fi
# Queue the successor before working, so the chain survives a crash or a timeout here.
sbatch --dependency=afterany:"$SLURM_JOB_ID" scripts/cluster/repro_chain.sbatch "${ARGS[@]}"

echo "$(date -Is) job $SLURM_JOB_ID" >>"$STATE/attempts/$TASK"
echo "task $TASK on $(hostname), $(date -Is)"
module load python/3.12  # the venv was built on this module (system python is 3.9)
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if python -u scripts/cluster/repro_deviations.py --task "$TASK"; then
  touch "$STATE/done/$TASK"
else
  touch "$STATE/failed/$TASK"
fi
echo "task $TASK ended $(date -Is)"
