"""Final-report analysis: performance on strongly non-additive pairs and by heuristic interaction type.

No retraining. Inputs (from the package root):
  tables/per_pair_results_all_models.csv  (one row per seed x pair x model)
  tables/EDA_pair_nonadditivity.csv       (ratio = ||residual|| / noise, heuristic 'type')
Outputs:
  tables/summary_by_interaction_group.csv   group x model x metric, mean and 95% CI
  tables/paired_diff_by_interaction_group.csv   group x comparison x metric, mean diff and 95% CI
CI = percentile bootstrap over test pairs (pair value = mean over the seeds it was tested in), as in 07_summarize.py.
"""
import os, sys
import numpy as np
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else '.'
P = pd.read_csv(os.environ.get('PER_PAIR', f'{root}/tables/per_pair_results_with_nowd.csv'))   # [修改 2026-12-01] 默认读含队友 A_nowd/AB_nowd 的结果（中期模型的行与原表完全相同）
E = pd.read_csv(f'{root}/tables/EDA_pair_nonadditivity.csv')[['pair', 'ratio', 'type']]
rng = np.random.default_rng(0)
B = 5000

MODELS = [m for m in ['additive', 'additive_train_mean', 'gears', 'B', 'A', 'AB', 'A_nowd', 'AB_nowd'] if m in set(P.model)]   # [修改 2026-12-01] 加入修正注意力后的 A/AB
MET = ['mse_de20', 'mse_nonadd20', 'resid2_pearson']
COMPARE = [('B', 'gears'), ('B', 'additive_train_mean'), ('gears', 'additive_train_mean'), ('A', 'gears'), ('AB', 'B'),
           ('A_nowd', 'gears'), ('AB_nowd', 'B'), ('A_nowd', 'A'), ('AB_nowd', 'AB')]   # [修改 2026-12-01]
COMPARE = [(a, b) for a, b in COMPARE if a in MODELS and b in MODELS]

# pair-level values: mean over seeds
V = P[P.model.isin(MODELS)].groupby(['model', 'pair'])[MET].mean().reset_index().merge(E, on='pair')

groups = {
    'all pairs': V.pair.unique(),
    'strong (ratio >= 2)': E.pair[E.ratio >= 2].values,
    'additive-like (ratio < 2)': E.pair[E.ratio < 2].values,
}
for t in ['buffering', 'dominant (epistatic)', 'synergistic', 'other non-additive']:
    groups[t] = E.pair[E.type == t].values


def boot(v):
    v = np.asarray(v, float)
    if len(v) < 3:
        return v.mean(), np.nan, np.nan
    bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return v.mean(), *np.percentile(bs, [2.5, 97.5])


def wide(met):
    return V.pivot(index='pair', columns='model', values=met)


rows, drows = [], []
for g, pairs in groups.items():
    for met in MET:
        W = wide(met).loc[lambda d: d.index.isin(pairs)]
        for m in MODELS:
            mu, lo, hi = boot(W[m])
            rows.append(dict(group=g, n_pairs=len(W), model=m, metric=met, mean=mu, ci_lo=lo, ci_hi=hi))
        for a, b in COMPARE:
            d = W[a] - W[b]
            mu, lo, hi = boot(d)
            better = (d < 0).mean() if met.startswith('mse') else (d > 0).mean()
            drows.append(dict(group=g, n_pairs=len(W), comparison=f'{a} - {b}', metric=met, mean_diff=mu,
                              ci_lo=lo, ci_hi=hi, frac_pairs_first_better=better))

S = pd.DataFrame(rows)
D = pd.DataFrame(drows)
S.to_csv(f'{root}/tables/summary_by_interaction_group.csv', index=False)
D.to_csv(f'{root}/tables/paired_diff_by_interaction_group.csv', index=False)

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 20)
order = list(groups)
for met in MET:
    print(f'\n=== {met}: mean over pairs ===')
    t = S[S.metric == met].pivot(index='group', columns='model', values='mean').loc[order, MODELS]
    t.insert(0, 'n', S[S.metric == met].groupby('group').n_pairs.first().loc[order])
    print(t.round(3))
print('\n=== paired differences (CI excludes 0 marked *) ===')
D['sig'] = np.where((D.ci_lo > 0) | (D.ci_hi < 0), '*', '')
D['txt'] = D.apply(lambda r: f"{r.mean_diff:+.3f} [{r.ci_lo:+.3f},{r.ci_hi:+.3f}]{r.sig}", axis=1)
for met in MET:
    print(f'\n-- {met} --')
    print(D[D.metric == met].pivot(index='group', columns='comparison', values='txt').loc[order])
