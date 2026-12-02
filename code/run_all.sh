#!/usr/bin/env bash
# Usage:  bash code/run_all.sh [epochs] [device] [seeds...]      e.g.  bash code/run_all.sh 20 cuda 1 2 3 4 5
# Expects next to code/:   data/norman/...        (GEARS-preprocessed Norman data)
#                          embeddings/            (optional: CRISPRGeneEffect.csv, GenePT_gene_embedding_ada_text.pickle)
# Runs one training at a time (memory-safe) and skips runs that already have results (resumable).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
EPOCHS=${1:-20}; DEV=${2:-cpu}; SEEDS=("${@:3}"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(1 2 3 4 5)
[ -f data/norman/perturb_processed.h5ad ] || { echo "Missing data/norman/perturb_processed.h5ad. Put the preprocessed Norman data in data/norman (or try: $PY code/00_get_data.py)"; exit 1; }
mkdir -p logs figures results
$PY code/01_cache_means.py       # per-condition mean expression cache
$PY code/02_eda_baselines.py     # EDA, non-additivity scores, figs 1-2
$PY code/03_baselines.py         # baselines (no change, mean effect, additive, scaled additive), seeds 1-5
$PY code/08_qc.py                # QC, fig 0
for s in "${SEEDS[@]}"; do
  for v in gears B A AB; do
    [ -f results/${v}_seed${s}_test.csv ] || $PY code/06_train.py --variant $v --seed $s --epochs $EPOCHS --device $DEV --threads 2 > logs/train_${v}_seed${s}.log 2>&1
  done
done
$PY code/07_summarize.py         # tables with 95% CIs, paired differences, figs 3-4
if [ -f embeddings/CRISPRGeneEffect.csv ] && [ -f embeddings/GenePT_gene_embedding_ada_text.pickle ]; then
  $PY code/09_align_embeddings.py; $PY code/10_coverage_norman.py
else
  echo "embeddings/ not found: skipping embedding alignment (09, 10)"
fi
