"""[新增 2026-11-30] Final report 里不需要重新训练的几项分析（对应中期报告第 5 节的承诺）：
  (1) subgroup counts：每个 seed 的测试集里 seen0/1/2 各有多少个 pair
  (2) gene-sharing-aware uncertainty：按基因做两向（pigeonhole）cluster bootstrap，和原来按 pair 的 bootstrap 对比
  (3) K562/A549 标签核实：obs['cell_type'] 的取值 + 对照细胞里红系 / 肺上皮标记基因的表达
  (4) PCA：对每个条件的平均扰动效应（相对对照）做 PCA，检查结构是否由少数强扰动主导

用法（在项目根目录下）：
  python code/12_final_analyses.py                          # 只做 (1)(2)，读 tables/ 里的现有结果
  python code/12_final_analyses.py data/norman/perturb_processed.h5ad   # 再加 (3)(4)，需要 h5ad（只要 h5py，不用装 GEARS）
默认读中期结果 tables/per_pair_results_all_models.csv；step5 重训跑完后可以设 PER_PAIR=results_step5/all_models_per_pair.csv 再跑一次。
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B = 10000
rng = np.random.default_rng(0)
PER_PAIR = os.environ.get('PER_PAIR', 'tables/per_pair_results_with_nowd.csv')   # [修改 2026-12-01] 默认改为含 A_nowd/AB_nowd 的结果
os.makedirs('tables', exist_ok=True); os.makedirs('figures', exist_ok=True)
allr = pd.read_csv(PER_PAIR)
allr = allr[allr.subgroup.isin(['combo_seen0', 'combo_seen1', 'combo_seen2'])]

# ---------------- (1) subgroup counts ----------------
one = allr[allr.model == allr.model.iloc[0]]
cnt = one.groupby(['seed', 'subgroup']).pair.nunique().unstack(fill_value=0)
cnt['total'] = cnt.sum(1)
uniq = one.groupby('subgroup').pair.nunique().rename('unique pairs (any seed)')
times = one.groupby('pair').seed.nunique()
cnt.loc['mean'] = cnt.mean().round(1)
cnt.to_csv('tables/final_subgroup_counts.csv')
print('== (1) test pairs per seed and subgroup\n', cnt, '\n', uniq.to_dict(),
      f'\n unique test pairs overall: {one.pair.nunique()}; times each pair is in a test set: '
      f'{times.value_counts().sort_index().to_dict()}')

# ---------------- (2) gene-sharing-aware CIs ----------------
MET = ['mse_de20', 'mse_nonadd20', 'dpearson_de20', 'resid2_pearson']
pv = allr.groupby(['model', 'pair'])[MET].mean()            # pair value = mean over the seeds it was tested in (same as 07_summarize)
pairs = sorted(allr.pair.unique())
genes = sorted({g for p in pairs for g in p.split('+')})
gi = {g: i for i, g in enumerate(genes)}
A = np.array([[gi[p.split('+')[0]] for p in pairs], [gi[p.split('+')[1]] for p in pairs]])   # 2 x n_pairs
gene_deg = pd.Series([g for p in pairs for g in p.split('+')]).value_counts()
print(f'\n== (2) {len(pairs)} pairs share {len(genes)} genes; pairs per gene: median {gene_deg.median():.0f}, '
      f'max {gene_deg.max()} ({gene_deg.index[0]}); {int((gene_deg >= 5).sum())} genes appear in >=5 pairs')

# 两向 pigeonhole bootstrap（Owen 2007 的思路）：有放回地抽基因，pair (a,b) 的权重 = a 被抽中的次数 × b 被抽中的次数。
# 共享同一个基因的 pair 会一起进出，所以 CI 会反映"结论是不是被少数几个基因撑起来的"。
W = np.empty((B, len(pairs)))
for k in range(B):
    c = np.bincount(rng.integers(0, len(genes), len(genes)), minlength=len(genes))
    W[k] = c[A[0]] * c[A[1]]
ok = W.sum(1) > 0
W = W[ok]

def boot_pair(v):
    v = np.asarray(v, float)
    return np.percentile(v[rng.integers(0, len(v), (B, len(v)))].mean(1), [2.5, 97.5])

def boot_gene(v):
    v = np.asarray(v, float)
    return np.percentile((W @ v) / W.sum(1), [2.5, 97.5])

def gene_jackknife(v):   # 去掉一个基因（连同它参与的所有 pair）后均值的最大变化，用来找"一个基因说了算"的情况
    v = pd.Series(np.asarray(v, float), index=pairs); out = {}
    for g in genes:
        keep = [p for p in pairs if g not in p.split('+')]
        out[g] = v[keep].mean()
    s = pd.Series(out); return s.idxmin(), s.min(), s.idxmax(), s.max()

order = [m for m in ['no_change', 'mean_effect', 'additive', 'additive_train_zero', 'additive_train_mean', 'scaled_additive',
                     'gears', 'B', 'A', 'AB', 'A_nowd', 'AB_nowd'] if m in set(allr.model)]   # [修改 2026-12-01]
rows = []
for m in order:
    for met in MET:
        v = pv.loc[m, met].reindex(pairs).values
        (pl, ph), (gl, gh) = boot_pair(v), boot_gene(v)
        rows.append(dict(model=m, metric=met, mean=v.mean(), pair_ci_lo=pl, pair_ci_hi=ph, gene_ci_lo=gl, gene_ci_hi=gh,
                         width_ratio=(gh - gl) / (ph - pl) if ph > pl else np.nan))
T = pd.DataFrame(rows); T.to_csv('tables/final_model_summary_gene_cluster_CI.csv', index=False)

COMP = [('B', 'gears'), ('B', 'additive_train_mean'), ('B', 'scaled_additive'), ('B', 'additive'), ('gears', 'additive_train_mean'),
        ('gears', 'scaled_additive'), ('A', 'gears'), ('AB', 'B'),
        ('A_nowd', 'gears'), ('AB_nowd', 'B'), ('A_nowd', 'A'), ('AB_nowd', 'AB')]   # [修改 2026-12-01] 修正注意力后的 A/AB
rows = []
for m, ref in COMP:
    if m not in order or ref not in order: continue
    for met in MET:
        d = (pv.loc[m, met] - pv.loc[ref, met]).reindex(pairs).values
        (pl, ph), (gl, gh) = boot_pair(d), boot_gene(d)
        jmin_g, jmin, jmax_g, jmax = gene_jackknife(d)
        rows.append(dict(comparison=f'{m} - {ref}', metric=met, mean_diff=d.mean(), pair_ci_lo=pl, pair_ci_hi=ph,
                         gene_ci_lo=gl, gene_ci_hi=gh, width_ratio=(gh - gl) / (ph - pl),
                         excludes_0_pair=not (pl <= 0 <= ph), excludes_0_gene=not (gl <= 0 <= gh),
                         drop1gene_min=jmin, drop1gene_min_gene=jmin_g, drop1gene_max=jmax, drop1gene_max_gene=jmax_g))
P = pd.DataFrame(rows); P.to_csv('tables/final_paired_diff_gene_cluster_CI.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(P[['comparison', 'metric', 'mean_diff', 'pair_ci_lo', 'pair_ci_hi', 'gene_ci_lo', 'gene_ci_hi', 'width_ratio',
         'excludes_0_pair', 'excludes_0_gene']].round(4).to_string(index=False))
flip = P[P.excludes_0_pair != P.excludes_0_gene]
print('\nconclusions that change when sharing genes is accounted for:', 'none' if flip.empty else '\n' + flip[['comparison', 'metric']].to_string(index=False))

# ---------------- (3)(4) need the h5ad ----------------
if len(sys.argv) < 2:
    sys.exit(0)
import h5py, scipy.sparse as sp
f = h5py.File(sys.argv[1], 'r')
n_obs, n_var = f['X'].attrs['shape']
X = sp.csr_matrix((f['X/data'][:], f['X/indices'][:], f['X/indptr'][:]), shape=(n_obs, n_var))
cat = lambda k: np.array([c.decode() for c in f[f'obs/__categories/{k}'][:]])[f[f'obs/{k}'][:]]
cond, ctype = cat('condition'), cat('cell_type')
gn = f['var/gene_name']
genes_v = np.array([g.decode() for g in gn[:]]) if gn.dtype.kind in 'OS' else \
    np.array([c.decode() for c in f['var/__categories/gene_name'][:]])[gn[:]]
print('\n== (3) obs["cell_type"] values:', pd.Series(ctype).value_counts().to_dict(), f'({n_obs} cells)')
Xc = X[cond == 'ctrl'].tocsc(); mu = np.asarray(Xc.mean(0)).ravel(); rank = (-mu).argsort().argsort() + 1
MK = dict(K562_erythroid=['HBG1', 'HBG2', 'HBZ', 'HBA1', 'GYPA', 'GYPB', 'TFRC', 'LMO2', 'SLC25A37', 'GATA1', 'TAL1'],
          A549_lung_epithelial=['NKX2-1', 'SFTPB', 'SFTPC', 'NAPSA', 'KRT7', 'KRT19', 'EPCAM', 'CDH1', 'CEACAM5', 'AKR1B10'])
rows = []
for grp, L in MK.items():
    for g in L:
        if g in genes_v:
            j = int(np.where(genes_v == g)[0][0])
            rows.append(dict(marker_set=grp, gene=g, in_panel=True, mean_log_expr=mu[j],
                             frac_ctrl_cells_detected=Xc[:, j].nnz / Xc.shape[0], expr_rank_of_5045=int(rank[j])))
        else:
            rows.append(dict(marker_set=grp, gene=g, in_panel=False))
MKT = pd.DataFrame(rows); MKT.to_csv('tables/final_celltype_markers.csv', index=False)
print(f'control cells: {Xc.shape[0]}\n', MKT.round(3).to_string(index=False))

# PCA on condition-level effects (mean - ctrl mean)
# 和 GEARS 加载后的数据保持一致：X+ctrl 和 ctrl+X 合并成一个单基因条件；去掉基因不在 GO 图里的条件（GEARS 会丢掉它们，284 -> 277）
import pickle, glob as _glob
g2g = [p for p in [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[1]))), 'gene2go_all.pkl'),
                   os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), 'gene2go_all.pkl')] if os.path.exists(p)]
go_genes = set(pickle.load(open(g2g[0], 'rb'))) if g2g else None
def canon(c):
    if c == 'ctrl': return c
    gs = [x for x in c.split('+') if x != 'ctrl']
    if go_genes is not None and any(x not in go_genes for x in gs): return None
    return gs[0] if len(gs) == 1 else c
cc = np.array([canon(c) for c in cond], dtype=object); use = np.array([c is not None for c in cc])
print(f' conditions after merging single-gene orientations and GO filtering: {len(set(cc[use]))} (incl. ctrl), {int(use.sum())} cells'
      + ('' if go_genes is not None else ' [gene2go_all.pkl not found: no GO filtering]'))
X, cond, n_obs = X[use], cc[use].astype(str), int(use.sum())
u, inv = np.unique(cond, return_inverse=True)
G = sp.csr_matrix((np.ones(n_obs), (inv, np.arange(n_obs))), shape=(len(u), n_obs))
ncell = np.asarray(G.sum(1)).ravel(); M = np.asarray((G @ X).todense()) / ncell[:, None]
x0 = M[list(u).index('ctrl')]
keep = np.array([c != 'ctrl' for c in u]); C = u[keep]; Dm = M[keep] - x0
kind = np.array(['double' if '+' in c else 'single' for c in C])
Dc = Dm - Dm.mean(0)
U, S, Vt = np.linalg.svd(Dc, full_matrices=False)
ev = S ** 2 / (S ** 2).sum(); Z = U * S
print(f'\n== (4) PCA on {len(C)} perturbation effect profiles ({Dm.shape[1]} genes)')
print(' variance explained PC1-10:', np.round(ev[:10], 3).tolist(), f'; PCs needed for 50%/80%: '
      f'{int(np.searchsorted(np.cumsum(ev), .5)) + 1}/{int(np.searchsorted(np.cumsum(ev), .8)) + 1}')
norm = np.linalg.norm(Dm, axis=1)
print(' Spearman(|PC1 score|, effect size ||delta||):', round(pd.Series(np.abs(Z[:, 0])).corr(pd.Series(norm), method='spearman'), 3))
# 每个 PC 由多少个条件主导：贡献最大的 5 个条件占该 PC 方差的比例
dom = []
for k in range(5):
    sq = Z[:, k] ** 2; top = np.argsort(-sq)[:5]
    dom.append(dict(PC=k + 1, var_explained=ev[k], top5_share=sq[top].sum() / sq.sum(), top5_conditions=', '.join(C[top])))
DOM = pd.DataFrame(dom); print(DOM.round(3).to_string(index=False))
top_genes = {f'PC{k+1}': ', '.join(genes_v[np.argsort(-np.abs(Vt[k]))[:8]]) for k in range(3)}
print(' top-loading genes:', top_genes)
# 去掉效应最大的 5% 条件后再做一次，看结构是否稳定
cut = norm <= np.quantile(norm, .95)
D2 = Dm[cut] - Dm[cut].mean(0); _, S2, Vt2 = np.linalg.svd(D2, full_matrices=False)
ev2 = S2 ** 2 / (S2 ** 2).sum()
sim = [abs(float(Vt[k] @ Vt2[k])) for k in range(3)]
print(' without top-5% effect sizes: PC1-3 var', np.round(ev2[:3], 3).tolist(), '; |cos| with full-data PC1-3:', np.round(sim, 2).tolist())
pcs = pd.DataFrame(Z[:, :5], columns=[f'PC{k+1}' for k in range(5)]); pcs.insert(0, 'condition', C); pcs.insert(1, 'kind', kind)
pcs['n_cells'] = ncell[keep]; pcs['effect_norm'] = norm
eda = 'tables/EDA_pair_nonadditivity.csv'
typ = pd.read_csv(eda).set_index('pair')['type'] if os.path.exists(eda) else pd.Series(dtype=str)
pcs['gi_type_heuristic'] = [typ.get(c, '') for c in C]
pcs.to_csv('tables/final_pca_conditions.csv', index=False)
pd.DataFrame(dict(PC=np.arange(1, 21), var_explained=ev[:20], cumulative=np.cumsum(ev)[:20])).to_csv('tables/final_pca_variance.csv', index=False)
# silhouette of heuristic GI types in PC1-10 (doubles only) — are "clusters" real?
try:
    from sklearn.metrics import silhouette_score
    dd = pcs[(pcs.kind == 'double') & (pcs.gi_type_heuristic != '')]
    if dd.gi_type_heuristic.nunique() > 1:
        idx = dd.index.values
        print(' silhouette of heuristic GI types (doubles, PC1-10):', round(float(silhouette_score(Z[idx, :10], dd.gi_type_heuristic)), 3),
              '(~0 = no separation)')
except ImportError:
    pass

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].bar(range(1, 21), ev[:20]); ax[0].plot(range(1, 21), np.cumsum(ev)[:20], 'k.-'); ax[0].set_xlabel('PC'); ax[0].set_ylabel('variance explained')
ax[0].set_title('Scree (perturbation effects)', fontsize=10)
for kd, mk in [('single', 'o'), ('double', '^')]:
    s = kind == kd; ax[1].scatter(Z[s, 0], Z[s, 1], s=12, marker=mk, alpha=.7, label=kd)
for i in np.argsort(-norm)[:8]:
    ax[1].annotate(C[i], (Z[i, 0], Z[i, 1]), fontsize=6)
ax[1].set_xlabel(f'PC1 ({ev[0]:.0%})'); ax[1].set_ylabel(f'PC2 ({ev[1]:.0%})'); ax[1].legend(fontsize=7); ax[1].set_title('Conditions on PC1/PC2', fontsize=10)
dmask = kind == 'double'
for t in sorted(set(pcs.gi_type_heuristic[dmask]) - {''}):
    s = dmask & (pcs.gi_type_heuristic.values == t); ax[2].scatter(Z[s, 0], Z[s, 1], s=14, alpha=.8, label=t)
ax[2].set_xlabel('PC1'); ax[2].set_ylabel('PC2'); ax[2].legend(fontsize=6); ax[2].set_title('Doubles by heuristic GI type', fontsize=10)
plt.tight_layout(); plt.savefig('figures/final_pca_perturbation_effects.png', dpi=160); plt.close()
print('\nsaved tables/final_*.csv and figures/final_pca_perturbation_effects.png')
