"""Summaries for the retrained A / A+B runs (no weight decay on the Set-Transformer module).
Same procedures as 07_summarize.py (pair-level bootstrap, ranking metrics). Interim tables are only read.
||dA+dB|| is taken from the no_change pred_mag column (distance of the control mean from the additive prediction)."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, wilcoxon
ROOT = Path(__file__).resolve().parents[1]
T, R, OUT = ROOT/'tables', ROOT/'retrain_nowd/results', ROOT/'retrain_nowd/summary'
old = pd.read_csv(T/'per_pair_results_all_models.csv')
new = pd.concat([pd.read_csv(f) for f in sorted(R.glob('*_nowd_seed*_test.csv'))])
allr = pd.concat([old, new]); allr.to_csv(OUT/'per_pair_results_with_nowd.csv', index=False)
allr = allr[allr.subgroup.isin(['combo_seen0', 'combo_seen1', 'combo_seen2'])]
for m in ('A', 'AB'):                       # same held-out (seed, pair) rows as the interim runs
    k = lambda n: set(map(tuple, allr[allr.model == n][['seed', 'pair']].values))
    assert k(m) == k(m + '_nowd') == k('gears'); print(m, 'test rows identical:', len(k(m)))
eff = allr[allr.model == 'no_change'].set_index(['seed', 'pair']).pred_mag
MET = ['mse_de20', 'mse_nonadd20', 'dpearson_de20', 'resid_pearson', 'resid2_pearson']
rng = np.random.default_rng(0); B = 10000
pv = lambda m, k: allr[allr.model == m].groupby('pair')[k].mean()
def ci(v):
    v = np.asarray(v, float); return (v.mean(), *np.percentile(v[rng.integers(0, len(v), (B, len(v)))].mean(1), [2.5, 97.5]))
def rank_partial(m, po='pred_mag2', oo='obs_mag2'):
    per = [(g[po].values, g[oo].values, eff.loc[list(zip(g.seed, g.pair))].values) for _, g in allr[allr.model == m].groupby('seed')]
    def st(p, o, a):
        if np.ptp(p) <= 1e-9: return 0.0
        rp, ro, ra = rankdata(p), rankdata(o), rankdata(a); res = lambda y: y - np.polyval(np.polyfit(ra, y, 1), ra)
        x, y = res(rp), res(ro); return 0.0 if x.std() < 1e-6 or y.std() < 1e-6 else float(np.corrcoef(x, y)[0, 1])
    bs = []
    for _ in range(500):
        vals = []
        for x in per:
            k = rng.integers(0, len(x[0]), len(x[0])); vals.append(st(*(v[k] for v in x)))
        bs.append(np.mean(vals))
    return (np.mean([st(*x) for x in per]), *np.percentile(bs, [2.5, 97.5]))
rows = []
for m in ['A_nowd', 'AB_nowd']:
    for k in MET:
        mu, lo, hi = ci(pv(m, k)); rows.append(dict(model=m, metric=k, mean=mu, ci_lo=lo, ci_hi=hi, seed_sd=allr[allr.model == m].groupby('seed')[k].mean().std()))
    mu, lo, hi = rank_partial(m); rows.append(dict(model=m, metric='rank_partial_spearman_mag2', mean=mu, ci_lo=lo, ci_hi=hi))
S = pd.DataFrame(rows); S.to_csv(OUT/'summary_ci_nowd.csv', index=False)
# check: this code reproduces the interim point estimates
ref = pd.read_csv(T/'model_summary_with_95CI.csv').set_index(['model', 'metric'])['mean']
for m in ['gears', 'A', 'AB', 'B']:
    assert abs(rank_partial(m)[0] - ref[m, 'rank_partial_spearman_mag2']) < 1e-6, m
    for k in MET: assert abs(pv(m, k).mean() - ref[m, k]) < 1e-9
print('interim point estimates reproduced')
out = []
pairs = [(m, r) for m in ['A_nowd', 'AB_nowd'] for r in ['gears', 'B', 'additive_train_mean', 'additive']] + [('A_nowd', 'A'), ('AB_nowd', 'AB'), ('AB_nowd', 'A_nowd')]
for m, r in pairs:
    for k in MET:
        d = (pv(m, k) - pv(r, k)).dropna(); mu, lo, hi = ci(d)
        sm = lambda n: allr[allr.model == n].groupby('seed')[k].mean(); sd = sm(m) - sm(r)
        better = (sd < 0) if k.startswith('mse') else (sd > 0)
        out.append(dict(model=m, ref=r, metric=k, mean_diff=mu, ci_lo=lo, ci_hi=hi, seeds_better=int(better.sum()), n_pairs=len(d)))
P = pd.DataFrame(out); P.to_csv(OUT/'paired_diffs_nowd.csv', index=False)
allr.groupby(['model', 'subgroup'])[MET].mean().to_csv(OUT/'summary_by_subgroup_with_nowd.csv')
pd.set_option('display.width', 200)
print(S.round(4).to_string(index=False))
print(P[P.metric.isin(['mse_de20', 'mse_nonadd20', 'resid2_pearson'])].round(4).to_string(index=False))
print(allr[allr.model.isin(['gears','B','A','A_nowd','AB','AB_nowd','additive_train_mean'])].groupby(['subgroup','model'])[['mse_de20','mse_nonadd20']].mean().round(3))
print('\nper-seed DE20 MSE'); print(allr[allr.model.isin(['gears','B','A','A_nowd','AB','AB_nowd'])].groupby(['seed','model']).mse_de20.mean().unstack().round(3))
for m in ['A_nowd', 'AB_nowd']:
    ep = []
    for s in range(1, 6):
        l = pd.read_csv(R/f'{m}_seed{s}_trainlog.csv'); assert len(l) == 20; ep.append(int(l.epoch[l.val_mse_de.idxmin()]))
    print(m, 'selected epochs', ep)
