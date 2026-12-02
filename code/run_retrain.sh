#!/usr/bin/env bash
# Retrain A and A+B without weight decay on the Set-Transformer module (set_agg.*).
# Usage:  bash code/run_retrain.sh [device]        Run from the package root, after run_all.sh steps 01-03.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}; DEV=${1:-cuda}
mkdir -p logs results
for s in 1 2 3 4 5; do
  for v in A AB; do
    [ -f results/${v}_nowd_seed${s}_test.csv ] || $PY -u code/06_train.py --variant $v --seed $s --epochs 20 --device $DEV --attn_wd 0 --suffix _nowd > logs/train_${v}_nowd_seed${s}.log 2>&1
  done
done
