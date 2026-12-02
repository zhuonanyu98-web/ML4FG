#!/usr/bin/env bash
# [新增 2026-11-29] 期末重训：换学习率调度，结果写到 results_<sched>/，不覆盖中期的 results/
# Usage:  bash code/run_v2.sh [epochs] [device] [sched] [seeds...]     e.g.  bash code/run_v2.sh 20 cuda step5 1 2 3 4 5
#   sched: step1 (GEARS 默认，每个 epoch 减半) | step5 (每 5 个 epoch 减半) | cosine
# 可续跑：已有结果的 (模型, seed) 会跳过；Colab 断线后重新运行同一条命令即可。
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
EPOCHS=${1:-20}; DEV=${2:-cuda}; SCHED=${3:-step5}; SEEDS=("${@:4}"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(1 2 3 4 5)
OUT=results_${SCHED}
DATA=${GEARS_DATA:-data}   # Colab 上可以把数据解压到本地磁盘并设置 GEARS_DATA，加载更快
[ -f $DATA/norman/perturb_processed.h5ad ] || { echo "Missing $DATA/norman/perturb_processed.h5ad (unzip data.zip first)"; exit 1; }
[ -f $DATA/go_essential_all_top21.csv ] || $PY code/go_cache.py $DATA   # GO 图缓存（单独进程，一次性）
mkdir -p logs figures results "$OUT"
[ -f results/cache.pkl ] || $PY code/01_cache_means.py                  # 均值缓存（训练和评估都要用）
[ -f results/baselines_per_pair.csv ] || $PY code/03_baselines.py       # 基线（只依赖划分，不受调度影响）
for s in "${SEEDS[@]}"; do
  for v in gears B A AB; do
    if [ -f "$OUT/${v}_seed${s}_test.csv" ]; then echo "skip ${v} seed${s}"; continue; fi
    echo "train ${v} seed${s} ($SCHED)"; date
    $PY code/06_train.py --variant $v --seed $s --epochs $EPOCHS --device $DEV --threads 2 --sched $SCHED --outdir "$OUT" > logs/train_${SCHED}_${v}_seed${s}.log 2>&1
  done
done
$PY code/07_summarize.py "$OUT"     # 汇总表写到 $OUT/，图写到 figures/*_${OUT}.png
echo "DONE -> $OUT"
