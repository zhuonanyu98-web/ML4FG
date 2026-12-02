"""[新增 2026-11-30] 汇总中期报告承诺的几组训练实验（哪组跑了就汇总哪组，没跑的自动跳过）：
  (A) 学习率调度对比：step1（中期，原 GEARS 设置） vs step5 vs const，模型 GEARS 和 GEARS+B
  (B) 调 B 的残差正则 λ：按 **验证集** mse_de 选 λ（测试集结果只作参考，不参与选择）
  (C) 同一划分换初始化：把"划分带来的差异"和"初始化带来的差异"分开
用法（项目根目录）：python code/13_extra_experiments.py
文件夹约定（和 colab_extra_experiments.ipynb 一致）：
  中期 step1 结果：per_run_results/（没有就用 results/）
  results_step5/  results_const/  results_step5_lam<λ>/（λ=1e-3 就是 results_step5/）  results_step5_init/
"""
import os, glob, re, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd

B = 5000
rng = np.random.default_rng(0)
SUB = ['combo_seen0', 'combo_seen1', 'combo_seen2']
MET = ['mse_de20', 'mse_nonadd20', 'dpearson_de20', 'resid2_pearson']
MODELS = ['gears', 'B']
os.makedirs('tables', exist_ok=True)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)


def load(d):
    """per-pair test rows + per-run trainlog summary (best epoch, best val mse_de) for one results folder"""
    fs = [f for f in glob.glob(f'{d}/*_seed*_test.csv')]
    if not fs: return None, None
    rows, runs = [], []
    for f in fs:
        tag = os.path.basename(f)[:-len('_test.csv')]
        m = re.match(r'(.+?)_seed(\d+)(?:_init(\d+))?$', tag)
        if not m: continue
        v, s, i = m.group(1), int(m.group(2)), int(m.group(3)) if m.group(3) else int(m.group(2))
        t = pd.read_csv(f); t['model'] = v; t['seed'] = s; t['init_seed'] = i; rows.append(t)
        lf = f'{d}/{tag}_trainlog.csv'
        if os.path.exists(lf):
            l = pd.read_csv(lf); k = l.val_mse_de.idxmin()
            runs.append(dict(model=v, seed=s, init_seed=i, best_epoch=int(l.epoch[k]), best_val_mse_de=float(l.val_mse_de[k]),
                             n_epochs=len(l)))
    df = pd.concat(rows); df = df[df.subgroup.isin(SUB)]
    return df, pd.DataFrame(runs)


def pairvec(df, m, met):   # pair -> mean over the runs in which it was a test pair
    return df[df.model == m].groupby('pair')[met].mean()


def gene_weights(pairs):
    genes = sorted({g for p in pairs for g in p.split('+')}); gi = {g: i for i, g in enumerate(genes)}
    A = np.array([[gi[p.split('+')[0]] for p in pairs], [gi[p.split('+')[1]] for p in pairs]])
    c = np.stack([np.bincount(rng.integers(0, len(genes), len(genes)), minlength=len(genes)) for _ in range(B)])
    W = c[:, A[0]] * c[:, A[1]]
    return W[W.sum(1) > 0]


def cis(v, W):
    v = np.asarray(v, float)
    pb = np.percentile(v[rng.integers(0, len(v), (B, len(v)))].mean(1), [2.5, 97.5])
    gb = np.percentile((W @ v) / W.sum(1), [2.5, 97.5])
    return v.mean(), pb[0], pb[1], gb[0], gb[1]


step1_dir = 'per_run_results' if glob.glob('per_run_results/*_seed*_test.csv') else 'results'
D = {'step1 (interim)': step1_dir, 'step5': 'results_step5', 'const': 'results_const'}
L = {k: load(d) for k, d in D.items()}
L = {k: v for k, v in L.items() if v[0] is not None}
print('found:', {k: f'{D[k]} ({v[0].groupby(["model"]).seed.nunique().to_dict()} seeds)' for k, v in L.items()})

# ---------------- (A) learning-rate schedule ----------------
if len(L) > 1:
    ref = L['step1 (interim)'][0]
    pairs = sorted(ref.pair.unique()); W = gene_weights(pairs)
    rows, diffs, eps = [], [], []
    for k, (df, runs) in L.items():
        for m in MODELS:
            if m not in set(df.model): continue
            ns = df[df.model == m].seed.nunique()
            for met in MET:
                v = pairvec(df, m, met).reindex(pairs)
                if v.isna().any():   # not all 5 splits run yet -> only the pairs that were tested
                    v = v.dropna()
                mu, pl, ph, gl, gh = cis(v.values, gene_weights(list(v.index)) if len(v) < len(pairs) else W)
                rows.append(dict(sched=k, model=m, metric=met, n_seeds=ns, n_pairs=len(v), mean=mu, pair_ci_lo=pl, pair_ci_hi=ph,
                                 gene_ci_lo=gl, gene_ci_hi=gh))
                if k != 'step1 (interim)':
                    # paired difference vs interim, only on the splits run in both
                    seeds = sorted(set(df[df.model == m].seed) & set(ref[ref.model == m].seed))
                    a = df[(df.model == m) & df.seed.isin(seeds)].groupby('pair')[met].mean()
                    b = ref[(ref.model == m) & ref.seed.isin(seeds)].groupby('pair')[met].mean()
                    d = (a - b).dropna()
                    mu, pl, ph, gl, gh = cis(d.values, gene_weights(list(d.index)))
                    diffs.append(dict(comparison=f'{m}: {k} - step1', metric=met, seeds=','.join(map(str, seeds)), n_pairs=len(d),
                                      mean_diff=mu, pair_ci_lo=pl, pair_ci_hi=ph, gene_ci_lo=gl, gene_ci_hi=gh))
            if runs is not None and len(runs):
                r = runs[runs.model == m].sort_values('seed')
                eps.append(dict(sched=k, model=m, best_epochs=r.best_epoch.tolist(), mean_best_val_mse_de=r.best_val_mse_de.mean(),
                                n_early=int((r.best_epoch <= 2).sum())))
    T = pd.DataFrame(rows); Dd = pd.DataFrame(diffs); E = pd.DataFrame(eps)
    T.to_csv('tables/final_extra_lr_schedule_summary.csv', index=False)
    Dd.to_csv('tables/final_extra_lr_schedule_paired_diff.csv', index=False)
    E.to_csv('tables/final_extra_lr_schedule_epochs.csv', index=False)
    print('\n== (A) learning-rate schedule: test metrics (pair value = mean over splits)')
    print(T.pivot_table(index=['model', 'sched'], columns='metric', values='mean').round(4))
    print('\nselected epochs per split (n_early = selected epoch <= 2):'); print(E.to_string(index=False))
    if len(Dd): print('\npaired differences vs interim (negative = lower MSE):'); print(Dd.round(4).to_string(index=False))

# ---------------- (B) residual regularisation lambda for B ----------------
lam_dirs = {1e-3: 'results_step5'} if os.path.isdir('results_step5') else {}
for d in glob.glob('results_step5_lam*'):
    try: lam_dirs[float(d.split('lam')[-1])] = d
    except ValueError: pass
lam = []
for lv, d in sorted(lam_dirs.items()):
    df, runs = load(d)
    if df is None or 'B' not in set(df.model): continue
    r = runs[runs.model == 'B']; t = df[df.model == 'B']
    lam.append(dict(lam_r=lv, folder=d, n_seeds=r.seed.nunique(), seeds=','.join(map(str, sorted(r.seed))),
                    mean_best_val_mse_de=r.best_val_mse_de.mean(), best_epochs=r.sort_values('seed').best_epoch.tolist(),
                    **{f'test_{m}': t.groupby('pair')[m].mean().mean() for m in MET}))
if len(lam) > 1:
    LT = pd.DataFrame(lam)
    full = LT[LT.n_seeds == LT.n_seeds.max()]
    LT['selected_by_val'] = LT.lam_r == full.loc[full.mean_best_val_mse_de.idxmin(), 'lam_r']
    LT.to_csv('tables/final_extra_lambda_B.csv', index=False)
    print('\n== (B) GEARS+B residual penalty: lambda chosen by mean VALIDATION mse_de over splits (test columns for reference only)')
    print(LT.drop(columns='folder').round(4).to_string(index=False))
    if LT.n_seeds.nunique() > 1: print(' note: lambdas with fewer splits are excluded from the selection')

# ---------------- (C) repeated initialisations within splits ----------------
if os.path.isdir('results_step5_init') and os.path.isdir('results_step5'):
    a, ra = load('results_step5'); b, rb = load('results_step5_init')
    if a is not None and b is not None:
        df = pd.concat([a, b])
        run = df.groupby(['model', 'seed', 'init_seed'])[MET].mean().reset_index()   # one number per run = mean over its test pairs
        out = []
        for m in MODELS:
            for met in ['mse_de20', 'mse_nonadd20', 'resid2_pearson']:
                r = run[run.model == m]; g = r.groupby('seed')[met]
                multi = g.count() > 1
                if multi.sum() == 0: continue
                within = g.var(ddof=1)[multi].mean()                   # init-to-init variance inside a split
                between = g.mean()[multi].var(ddof=1)                  # variance of split means
                out.append(dict(model=m, metric=met, n_splits_with_repeats=int(multi.sum()), inits_per_split=g.count()[multi].tolist(),
                                within_split_sd=np.sqrt(within), between_split_sd=np.sqrt(between),
                                share_of_variance_from_init=within / (within + between)))
        # does B beat GEARS on every (split, init)?
        piv = run.pivot_table(index=['seed', 'init_seed'], columns='model', values='mse_de20')
        if set(MODELS) <= set(piv.columns):
            dd = (piv['B'] - piv['gears']).dropna()
            print(f'\n== (C) B - GEARS mse_de20 per (split, init): B better in {int((dd < 0).sum())}/{len(dd)} runs; '
                  f'range {dd.min():.4f} to {dd.max():.4f}')
        O = pd.DataFrame(out); O.to_csv('tables/final_extra_init_variance.csv', index=False)
        run.to_csv('tables/final_extra_init_per_run.csv', index=False)
        print(' variance decomposition (per-run mean over test pairs):'); print(O.round(4).to_string(index=False))
print('\nsaved tables/final_extra_*.csv')
