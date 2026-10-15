#!/usr/bin/env bash
# E4/E5 pilot grid on test seeds 1-3, every regime. Usage: scripts/run_e4_e5.sh [JOBS]
#   e4e5_<regime>_mu<f>      fixed budget, mu = f (E5 curve; mu0.16 is the E4 baseline)
#   e4e5_<regime>_<rule>     adaptive budget rule (E4), settings from the config
# No setting is tuned on these seeds: the budget settings are declared in the configs.
# Threads are pinned so parallel runs do not oversubscribe the CPU.
set -euo pipefail
JOBS=${1:-4}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for regime in stable noise gradual abrupt; do for seed in 1 2 3; do
  S="configs/e4_$regime.yaml --graph-seed $seed --algo-seed $seed --out results"
  for mu in 0.05 0.10 0.16 0.25 0.50 1.0; do
    echo "$S --param budget=fixed --param mu=$mu --name e4e5_${regime}_mu$mu"
  done
  for rule in median_mad past_calibrated; do
    echo "$S --param budget=$rule --name e4e5_${regime}_$rule"
  done
  # tau = alpha 0.01 level from reports/e4b_tau_calibration.csv (validation seeds)
  echo "$S --param budget=absolute --param budget_tau=0.108719 --name e4e5_${regime}_absolute"
done; done | xargs -P "$JOBS" -L 1 .venv/bin/python -m dgc.runner.run >/dev/null
