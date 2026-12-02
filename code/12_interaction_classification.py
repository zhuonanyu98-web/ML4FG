"""Interaction classification: does a model's predicted interaction strength identify the non-additive pairs?

Label.  A pair is "interacting" if its measured non-additive residual exceeds THR times the noise estimate (the `ratio`
        column of pair_nonadditivity.csv, written by 02_eda_baselines.py). This is a proxy label, not Norman et al.'s classes.
Score.  The model's predicted deviation from the additive prediction, i.e. the norm of (prediction - additive reference):
          pred_mag  : reference = ordinary additive prediction
          pred_mag2 : reference = scaled additive prediction
        Both are written per held-out pair by 03_baselines.py and 06_train.py.
Controls.  no_change, mean_effect and the train-only additive baselines give scores that are simple functions of the
        single-gene effect sizes. They are kept on purpose: pairs with large single effects tend to have larger residuals,
        so a model has to beat these to show it recovers more than effect size.
        Constant scores (additive, scaled additive) give AUROC 0.5 and auPR = prevalence by construction.
Statistics.  Metrics are computed inside each seed's held-out pairs and averaged over seeds. 95% CIs bootstrap the pairs
        within each seed; every model uses the same resampled pairs, so differences between models are paired.
Not done.  Interaction TYPES (buffering, dominant, ...) are not classified: too few pairs per class (e.g. 2 synergistic).

Usage:  python code/12_interaction_classification.py [--thr 2 1.5 3] [--boot 500]
"""
import os, argparse, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
R = Path(os.environ.get('GEARS_RESULTS', BASE / 'results'))
ap = argparse.ArgumentParser()
ap.add_argument('--per_pair', help='per-pair results of all models (default: results/all_models_per_pair.csv or tables/per_pair_results_all_models.csv)')
ap.add_argument('--pair_table', help='pair non-additivity table (default: results/pair_nonadditivity.csv or tables/EDA_pair_nonadditivity.csv)')
ap.add_argument('--out', help='output folder (default: next to the per-pair table)')
ap.add_argument('--thr', type=float, nargs='+', default=[2.0, 1.5, 3.0], help='label thresholds; the first one is the main analysis')
ap.add_argument('--scores', nargs='+', default=['pred_mag', 'pred_mag2'], help='the first one is the main analysis')
ap.add_argument('--boot', type=int, default=500)
a = ap.parse_args()

def find(arg, *cands):
    for c in ([arg] if arg else []) + [str(x) for x in cands]:
        if os.path.exists(c): return c
    raise FileNotFoundError(f'none of these exist: {[arg] + [str(x) for x in cands]}')
f_pp = find(a.per_pair, R / 'all_models_per_pair.csv', BASE / 'tables' / 'per_pair_results_all_models.csv')
f_pt = find(a.pair_table, R / 'pair_nonadditivity.csv', BASE / 'tables' / 'EDA_pair_nonadditivity.csv')
OUT = Path(a.out) if a.out else Path(f_pp).parent; OUT.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(f_pp); lab = pd.read_csv(f_pt)[['pair', 'ratio']]
need = {'seed', 'pair', 'subgroup', 'model'} | set(a.scores)
assert need <= set(d.columns), f'missing columns: {need - set(d.columns)}'
d = d[d.subgroup.isin(['combo_seen0', 'combo_seen1', 'combo_seen2'])].merge(lab, on='pair', how='left')
assert d.ratio.notna().all(), 'some pairs have no label in the pair table'
ORDER = ['no_change', 'mean_effect', 'additive_train_zero', 'additive_train_mean', 'additive', 'scaled_additive', 'gears', 'B', 'A', 'AB']
models = [m for m in ORDER if m in set(d.model)] + [m for m in sorted(set(d.model)) if m not in ORDER]
REFS = [m for m in ('no_change', 'gears') if m in models]
NAMES = dict(no_change='No change', mean_effect='Mean effect', additive_train_zero='Additive (train-only, 0)', additive_train_mean='Additive (train-only, mean)',
             additive='Additive (oracle)', scaled_additive='Scaled additive', gears='GEARS', B='GEARS+B', A='GEARS+A', AB='GEARS+A+B')
rng = np.random.default_rng(0)
TOL = 1e-9    # predicted deviations below this are floating-point noise, treated as exactly 0 (same convention as 07_summarize.py)
print(f'per-pair table: {f_pp}\npair table: {f_pt}\nmodels: {models}', flush=True)

rows, drows = [], []
for score in a.scores:
    per_seed = {}
    for sd, g in d.groupby('seed'):
        w = g.pivot(index='pair', columns='model', values=score).reindex(columns=models).dropna()
        w = w.where(w >= TOL, 0.0)          # rounding noise (~1e-16) must not rank pairs; it scales with effect size
        per_seed[sd] = (w, g.drop_duplicates('pair').set_index('pair').ratio.reindex(w.index).values)
    for thr in a.thr:
        def one(sel):
            """sel: seed -> indices of pairs. Returns {model: (AUROC, auPR)} averaged over the seeds that have both classes."""
            acc = {m: [] for m in models}
            for sd, idx in sel.items():
                w, ratio = per_seed[sd]; y = (ratio[idx] >= thr).astype(int)
                if y.min() == y.max(): continue
                for m in models:
                    s = w[m].values[idx]; acc[m].append((roc_auc_score(y, s), average_precision_score(y, s)))
            return {m: np.mean(v, 0) for m, v in acc.items() if v}
        est = one({sd: np.arange(len(v[1])) for sd, v in per_seed.items()})
        prev = float(np.mean([(v[1] >= thr).mean() for v in per_seed.values()]))
        draws = [one({sd: rng.integers(0, len(v[1]), len(v[1])) for sd, v in per_seed.items()}) for _ in range(a.boot)]
        n_pos = int((lab.ratio >= thr).sum())
        for m in models:
            x = np.array([dr[m] for dr in draws if m in dr]); lo, hi = np.percentile(x, [2.5, 97.5], axis=0)
            rows.append(dict(score=score, thr=thr, model=m, n_pos_all_pairs=n_pos, prevalence=prev,
                             auroc=est[m][0], auroc_lo=lo[0], auroc_hi=hi[0], auprc=est[m][1], auprc_lo=lo[1], auprc_hi=hi[1]))
            for ref in REFS:
                if m == ref: continue
                dd = np.array([dr[m] - dr[ref] for dr in draws if m in dr and ref in dr]); l2, h2 = np.percentile(dd, [2.5, 97.5], axis=0)
                drows.append(dict(score=score, thr=thr, model=m, ref=ref, d_auroc=est[m][0] - est[ref][0], d_auroc_lo=l2[0], d_auroc_hi=h2[0],
                                  d_auprc=est[m][1] - est[ref][1], d_auprc_lo=l2[1], d_auprc_hi=h2[1]))
res, dres = pd.DataFrame(rows), pd.DataFrame(drows)
res.to_csv(OUT / 'interaction_classification.csv', index=False); dres.to_csv(OUT / 'interaction_classification_paired.csv', index=False)

main = res[(res.score == a.scores[0]) & (res.thr == a.thr[0])].set_index('model').loc[models]
pd.set_option('display.width', 220)
print(f'\nMAIN: label ratio>={a.thr[0]} ({int(main.n_pos_all_pairs.iloc[0])} positive pairs), score {a.scores[0]}, prevalence {main.prevalence.iloc[0]:.3f}')
print(main[['auroc', 'auroc_lo', 'auroc_hi', 'auprc', 'auprc_lo', 'auprc_hi']].round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True); y = np.arange(len(models))[::-1]
for axx, (k, ttl) in zip(ax, (('auroc', 'AUROC'), ('auprc', 'auPR'))):
    col = ['0.5' if m in ('no_change', 'mean_effect', 'additive_train_zero', 'additive_train_mean', 'additive', 'scaled_additive') else 'C0' for m in models]
    for yi, m, c in zip(y, models, col):
        r = main.loc[m]; axx.errorbar(r[k], yi, xerr=[[r[k] - r[k + '_lo']], [r[k + '_hi'] - r[k]]], fmt='o', color=c, capsize=3)
    axx.axvline(0.5 if k == 'auroc' else main.prevalence.iloc[0], c='gray', lw=.7, ls='--'); axx.set_title(ttl + ' (95% CI)', fontsize=10)
ax[0].set_yticks(y); ax[0].set_yticklabels([NAMES.get(m, m) for m in models])
plt.tight_layout(); plt.savefig(OUT / 'interaction_classification.png', dpi=160); plt.savefig(OUT / 'interaction_classification.pdf')
print('\nsaved in', OUT, ': interaction_classification.csv, interaction_classification_paired.csv, .png, .pdf')
