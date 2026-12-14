#!/usr/bin/env bash
# Generate Birth-Death benchmarks matching DyG-MF Appendix C (Li et al., WWW 2025), with
# the authors' own generator binary (external/DyG-MF/Dirth-Death/bench_birthdeath,
# Linux x86-64; runs on the cluster, not on macOS).
#
# Appendix C: 10 timestamps, 30K vertices, average degree 100, maximum degree 200,
# 40-60 communities, mixing parameter 0.2, and per step "5% existing communities are
# removed/generated". The binary takes community SIZES, not a count: sizes 500-750
# with its default size exponent (t2 = 1) give about 49 communities on 30K nodes.
# 5% of ~50 communities is 2.5 per step, so this is an approximation: BIRTH/DEATH = 2
# gives about 4%, 3 about 6%. Default 2; check_birthdeath.py reports the realised rate.
#
# Usage: scripts/cluster/gen_birthdeath_paper.sh [SEED ...]   (default seeds 1-5)
# Output: data/birthdeath_paper/seed<N>/birthdeath.t01..t10.{edges,comm,stats}
#         + birthdeath.timeline, readable by dgc.data.loaders.load_birthdeath.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="$ROOT/external/DyG-MF/Dirth-Death/bench_birthdeath"
N="${N:-30000}"
K="${K:-100}"
MAXK="${MAXK:-200}"
MU="${MU:-0.2}"
MINC="${MINC:-500}"
MAXC="${MAXC:-750}"
STEPS="${STEPS:-10}"
BIRTH="${BIRTH:-2}"
DEATH="${DEATH:-2}"
SEEDS=("${@:-1 2 3 4 5}")

for seed in ${SEEDS[@]}; do
  out="$ROOT/data/birthdeath_paper/seed$seed"
  mkdir -p "$out"
  # The binary writes into the working directory, so run it from the output folder.
  (cd "$out" && "$BIN" -N "$N" -k "$K" -maxk "$MAXK" -mut "$MU" -muw "$MU" \
      -minc "$MINC" -maxc "$MAXC" -s "$STEPS" -birth "$BIRTH" -death "$DEATH" \
      -seed "$seed" > generator.log 2>&1)
  printf 'N=%s k=%s maxk=%s mut=muw=%s minc=%s maxc=%s s=%s birth=%s death=%s seed=%s\n' \
    "$N" "$K" "$MAXK" "$MU" "$MINC" "$MAXC" "$STEPS" "$BIRTH" "$DEATH" "$seed" > "$out/PARAMS"
  echo "seed $seed: $(ls "$out" | grep -c '\.edges$') snapshots, $(wc -l < "$out/birthdeath.t01.comm") communities at t01"
done
