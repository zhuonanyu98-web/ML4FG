"""Aggregate all seeds. 95% CIs = percentile cluster bootstrap over test PAIRS (pair value = mean over the seeds in
which it was a test pair), 10,000 resamples; seed-to-seed sd is reported alongside."""
import warnings; warnings.filterwarnings('ignore')
import sys, os; sys.path.insert(0, 'code')   # [修改 2026-11-29] 加 os
import pandas as pd, numpy as np, glob
from scipy.stats import rankdata
from common import single_mean, x0
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon
# [修改 2026-11-29] 可以指定模型结果文件夹：python code/07_summarize.py results_step5（默认 results）；基线始终读 results/
R = sys.argv[1].rstrip('/') if len(sys.argv) > 1 else 'results'; B = 10000; rng = np.random.default_rng(0)
FIG = '' if R == 'results' else '_' + os.path.basename(R)   # 图文件名后缀，避免覆盖中期的图
base = pd.read_csv('results/baselines_per_pair.csv')   # [修改 2026-11-29] 基线固定从 results/ 读
mf = sorted(glob.glob(f'{R}/*_seed*_test.csv'))
allr = pd.concat([base] + [pd.read_csv(f) for f in mf]); allr.to_csv(f'{R}/all_models_per_pair.csv', index=False)
allr = allr[allr.subgroup.isin(['combo_seen0', 'combo_seen1', 'combo_seen2'])]            # held-out doubles only
# [修改 2026-11-10] 加入两个只用训练集的 additive baseline
names = dict(no_change='No change', mean_effect='Mean effect', additive='Additive', additive_train_zero='Additive (train-only, unseen=0)',
             additive_train_mean='Additive (train-only, unseen=mean)', scaled_additive='Scaled additive',
             gears='GEARS', B='GEARS+B', A='GEARS+A', AB='GEARS+A+B')
order = [m for m in names if m in set(allr.model)]
# seeds actually present per model (models trained for fewer seeds are flagged, not silently mixed)
nseed = allr.groupby('model').seed.nunique(); print('seeds per model:', nseed.to_dict())
# [修改 2026-11-10] 指标加入 resid_pearson（reviewer 建议的版本）
MET = ['mse_de20', 'mse_nonadd20', 'dpearson_de20', 'resid_pearson', 'resid2_pearson']
# resid_pearson = reviewer's suggestion (vs plain additive); gameable here because doubles are buffered (no_change scores high).
# resid2_pearson (vs scaled additive) = main residual metric.
def pairvec(m, met):   # pair -> mean over seeds
    return allr[allr.model == m].groupby('pair')[met].mean()
def ci(v):
    v = np.asarray(v, float); bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return v.mean(), *np.percentile(bs, [2.5, 97.5])
rows = []
for m in order:
    for met in MET:
        mu, lo, hi = ci(pairvec(m, met)); sd = allr[allr.model == m].groupby('seed')[met].mean().std()
        rows.append(dict(model=m, metric=met, mean=mu, ci_lo=lo, ci_hi=hi, seed_sd=sd, n_pairs=len(pairvec(m, met)), n_seeds=nseed[m]))
    # pair ranking, computed WITHIN each seed's test set then averaged over seeds; bootstrap resamples pairs within seed.
    # (a) Spearman(pred, measured) interaction magnitude beyond scaled additive; (b) partial Spearman controlling for
    # ||dA+dB|| (big effects -> big residuals, so (a) alone is confounded with effect size). Constant/degenerate -> 0.
    def rk(po, oo, partial):
        per = []
        for sd, g in allr[allr.model == m].groupby('seed'):
            pv, ov = g[po].values, g[oo].values
            an = np.array([np.linalg.norm((single_mean(q.split('+')[0]) - x0) + (single_mean(q.split('+')[1]) - x0)) for q in g.pair])
            per.append((pv, ov, an))
        def st(pv, ov, an):
            if np.ptp(pv) <= 1e-9: return 0.0
            if not partial: return float(spearmanr(pv, ov)[0])
            rp, ro, ra = rankdata(pv), rankdata(ov), rankdata(an); res = lambda y: y - np.polyval(np.polyfit(ra, y, 1), ra)
            a_, b_ = res(rp), res(ro)
            return 0.0 if a_.std() < 1e-6 or b_.std() < 1e-6 else float(np.corrcoef(a_, b_)[0, 1])
        obs = np.mean([st(*x) for x in per])
        bs = [np.mean([st(*(arr[k] for arr in x)) for x in per for k in [rng.integers(0, len(x[0]), len(x[0]))]]) for _ in range(500)]
        return obs, *np.percentile(bs, [2.5, 97.5])
    # [修改 2026-11-10] 加入相对普通 additive 的排序 Spearman / 偏 Spearman
    for tag, po, oo, part in [('rank_spearman_mag', 'pred_mag', 'obs_mag', False), ('rank_partial_spearman_mag', 'pred_mag', 'obs_mag', True),
                              ('rank_spearman_mag2', 'pred_mag2', 'obs_mag2', False), ('rank_partial_spearman_mag2', 'pred_mag2', 'obs_mag2', True)]:
        mu, lo, hi = rk(po, oo, part)
        rows.append(dict(model=m, metric=tag, mean=mu, ci_lo=lo, ci_hi=hi, seed_sd=np.nan, n_pairs=len(pairvec(m, 'mse_all')), n_seeds=nseed[m]))
T = pd.DataFrame(rows); T.to_csv(f'{R}/summary_ci.csv', index=False)
pd.set_option('display.width', 220); print(T.pivot(index='model', columns='metric', values='mean').loc[order].round(4))
# paired differences with CIs (same pairs), vs additive / scaled additive / GEARS
out = []
for m in order:
    # [修改 2026-11-10] 配对比较加入 train-only additive 和 GEARS+B 作对照
    for ref in ['additive', 'additive_train_zero', 'additive_train_mean', 'scaled_additive', 'gears', 'B']:
        if m == ref or ref not in order: continue
        for met in MET:
            d = (pairvec(m, met) - pairvec(ref, met)).dropna(); mu, lo, hi = ci(d)
            try: pw = wilcoxon(d).pvalue
            except Exception: pw = np.nan
            out.append(dict(model=m, ref=ref, metric=met, mean_diff=mu, ci_lo=lo, ci_hi=hi, wilcoxon_p=pw, n_pairs=len(d)))
pd.DataFrame(out).to_csv(f'{R}/paired_diffs_ci.csv', index=False)
allr.groupby(['model', 'subgroup'])[MET].mean().loc[order].to_csv(f'{R}/summary_by_subgroup.csv')
# figures: forest plot with CIs
# [修改 2026-11-10] 子图数随指标数自动调整（原来写死 4 个，会漏画 resid2_pearson）
fig, ax = plt.subplots(1, len(MET), figsize=(3.8 * len(MET), 3.6), sharey=True)
for a, met in zip(ax, MET + []):
    t = T[T.metric == met].set_index('model').loc[order]; y = np.arange(len(order))[::-1]
    a.errorbar(t['mean'], y, xerr=[t['mean'] - t.ci_lo, t.ci_hi - t['mean']], fmt='o', capsize=3); a.set_title(met, fontsize=10)
    if met in ('resid_pearson', 'resid2_pearson'): a.axvline(0, c='gray', lw=.7)
    if met.startswith('mse'): a.set_xscale('log')
ax[0].set_yticks(np.arange(len(order))[::-1]); ax[0].set_yticklabels([names[m] for m in order]); plt.tight_layout(); plt.savefig(f'figures/fig3_results_ci{FIG}.png', dpi=160); plt.close()
fig, ax = plt.subplots(figsize=(5, 3.5))
for m in order:
    for f in glob.glob(f'{R}/{m}_seed*_trainlog.csv'):
        l = pd.read_csv(f); ax.plot(l.epoch, l.val_mse_de, marker='o', color=f'C{order.index(m)}', alpha=.6, label=names[m] if f.endswith('seed1_trainlog.csv') else None)
ax.set_xlabel('epoch'); ax.set_ylabel('val MSE (top-20 DE)'); ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(f'figures/fig4_curves{FIG}.png', dpi=160)   # [修改 2026-11-29] 图名加后缀（fig3 同）
