# Predicting nonadditive gene perturbation responses with GEARS

ML4FG final project. Jiarui Wang, Zhuonan Yu, Bingling Lu.

We compared GEARS with three variants on held-out double perturbations of the Norman 2019 CRISPRa Perturb-seq data:
**A** (Set Transformer attention pooling), **B** (additive residual prediction) and **A+B**, together with six baselines.

## What is existing work and what is ours

* Existing: the Norman dataset (GEO GSE133344) and its GEARS preprocessing, the GEARS model and the `cell-gears` package,
  the Set Transformer blocks, DepMap gene-effect data and GenePT embeddings.
* Ours: the code in `code/` (integration of A and B into GEARS, baselines, evaluation metrics, summaries, interaction
  classification, attention diagnostics and follow-up training) and the result files in this package.

## Large files (Google Drive)

Processed data (`perturb_processed.h5ad`, `cell_graphs.pkl`), per-run test predictions (`*_testpreds.npz`) and the aligned
embeddings (`aligned_embeddings_DepMap_GenePT.npz`, 173 MB) are not in this repository. They are in a Google Drive folder:
**[PENDING: Drive link]**. Put `data/` and the `.npz` files in the folder layout described below before running the scripts.

## Additional analyses (`code_extra/`, `tables_extra/`)

Gene-cluster confidence intervals, subgroup and interaction-type comparisons, subgroup counts, the K562 check and PCA
(`11_by_interaction_type.py`, `12_final_analyses.py`) and the prepared but unfinished learning-rate and initialization
experiments (`06_train.py` with `--sched`, `13_extra_experiments.py`, `colab_extra_experiments.ipynb`, `run_v2.sh`).
`code_extra/06_train.py` and `code_extra/07_summarize.py` are a separate version of the training and summary scripts with
extra options. The unfinished experiments produced no results, so no table here depends on them.
Their scripts read the files in `tables/` and `retrain_nowd/summary/`.

## Contents

The project is shared as two archives that unpack into the same folder: code (this README, `code/`, `requirements.txt`)
and results (everything else). The processed input data (`data.zip`) are shared separately.

| Path | Content |
|---|---|
| `code/` | all scripts (see below) |
| `tables/` | EDA, QC, baselines and summaries of GEARS, B, original A and original A+B; aligned embeddings |
| `per_run_results/` | per model and seed: test metrics, training curve, test predictions (original runs) |
| `training_logs/` | logs of the original runs |
| `retrain_nowd/results/` | retrained A and A+B: the same files, attention weights, one-epoch weight-decay test logs |
| `retrain_nowd/summary/` | summaries, paired differences, subgroup table and interaction classification including retrained models |
| `retrain_nowd/logs/` | retraining logs and recorded package versions |
| `figures/` | report figures (PDF and PNG) |

Naming: `gears`, `B`, `A`, `AB` are the original runs. `A_nowd` and `AB_nowd` are the retrained runs without weight decay on
the attention module. In the original A and A+B runs the attention query and key projections collapsed to zero, so both
genes received weights of 0.5. The retraining was added after the original test results had been seen.

### Main columns and tables

* `mse_de20`, `mse_nonadd20`: error on the top-20 differentially expressed genes and on the 20 most nonadditive genes.
* `dpearson_de20`: "Change r" in the report. `resid2_pearson`: "Scaled residual r".
* `tables/model_summary_with_95CI.csv` and `retrain_nowd/summary/summary_ci_nowd.csv`: report Table 1.
* `tables/paired_differences_with_95CI.csv` and `retrain_nowd/summary/paired_diffs_nowd.csv`: paired comparisons.
* `retrain_nowd/summary/interaction_classification*.csv`: interaction classification with all models.

## Reproduce summaries and figures (CPU, no training)

Unpack both archives into one folder and run from that folder:

```bash
python code/13_analyze_retrain.py
```
```bash
python code/12_interaction_classification.py --per_pair retrain_nowd/summary/per_pair_results_with_nowd.csv --pair_table tables/EDA_pair_nonadditivity.csv --out retrain_nowd/summary
```
```bash
python code/14_make_figures.py
```

Figure files and report figures: `fig1_overview` = Figure 1, `fig2_eda` = Figure 2, `fig4_paired` = Figure 3,
`fig6_classification` = Figure 4, `fig7_attention` = Figure 5, `fig3_metrics` = Figure A1, `fig5_curves` = Figure A2.
`figures/attention_smoke_qnorms.csv` holds the values of Figure 5, taken from `retrain_nowd/results/smoke_attn_*.log`.

## Run the full pipeline (training needs a GPU)

1. Unpack `data.zip` in the package root so that `data/norman/perturb_processed.h5ad` exists.
2. Install: `pip install -r requirements.txt`, then `pip install --no-deps cell-gears==0.1.2`.
3. Original runs: `bash code/run_all.sh 20 cuda 1 2 3 4 5` (new outputs go to `results/`; finished runs are skipped).
4. Retraining: `bash code/run_retrain.sh cuda`.

Do not set the `GEARS_*` environment variables when using this default layout.
`run_all.sh` also needs `embeddings/` (DepMap `CRISPRGeneEffect.csv`, DepMap Public 26Q3, and
`GenePT_gene_embedding_ada_text.pickle`) for scripts 09 and 10. It skips them if the files are absent.
The embeddings were only aligned and checked for coverage. No model used them.

Training one model on one split took about 43 to 45 minutes on a Colab T4 with a high-RAM runtime during retraining.
A 12 GB runtime ran out of memory.

| Script | Purpose |
|---|---|
| `00_get_data.py`, `00_load.py` | optional data download and inspection |
| `01_cache_means.py` | mean expression per condition |
| `02_eda_baselines.py`, `08_qc.py` | exploratory analysis, nonadditivity scores, QC |
| `03_baselines.py` | baselines on the five splits |
| `05_check_variants.py` | check that the variant model with A and B switched off equals stock GEARS |
| `06_train.py`, `variants.py`, `common.py` | training, model variants, metrics |
| `07_summarize.py` | confidence intervals and paired differences (models without the `_nowd` suffix) |
| `09_align_embeddings.py`, `10_coverage_norman.py` | embedding alignment and coverage |
| `11_attention.py` | PMA attention weights of retrained models against a dominant-gene heuristic |
| `12_interaction_classification.py` | AUROC and auPR for nonadditive pairs |
| `13_analyze_retrain.py` | summaries that include the retrained runs |
| `14_make_figures.py` | report figures |

`11_attention.py` needs the trained checkpoints (`*_nowd_seed*.pt`, not included) and `pair_nonadditivity.csv` in
`results/`. Its outputs from our runs are in `retrain_nowd/results/`.

One-epoch weight-decay test (model A, seed 1). Run once as shown and once without `--attn_wd 0` (use another suffix):

```bash
python -u code/06_train.py --variant A --seed 1 --epochs 1 --device cuda --smoke --attn_wd 0 --suffix _t_nowd
```

## Reproducibility notes

* `06_train.py` is the script used for retraining. With default options it uses the settings of the original runs.
* The original runs used an earlier copy of the scripts. Compared with the `common.py` here, that copy set paths
  differently and used a tolerance of 0 instead of 1e-9 for constant vectors in correlations.
* `tables/per_pair_results_all_models.csv` is the input for all original-run summaries. Bootstrap interval endpoints can
  differ slightly if the random draws differ.
* Each model was trained once per split. Test sets overlap between splits.
* The loaded data object lists the cell type as A549 although the source experiment used K562. We did not resolve this.
