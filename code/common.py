import os, numpy as np, pandas as pd, pickle
from scipy.stats import pearsonr, spearmanr
pd.Series.nonzero = lambda self: np.asarray(self).nonzero()   # pandas2/scipy sparse-indexing compat for cell-gears 0.1.2
from pathlib import Path
BASE = Path(os.environ.get('GEARS_BASE', Path(__file__).resolve().parents[1]))   # package root (the folder that contains code/)
D = os.environ.get('GEARS_DATA', str(BASE / 'data'))                  # folder that contains norman/
R = os.environ.get('GEARS_RESULTS', str(BASE / 'results'))
EMB = os.environ.get('GEARS_EMBEDDINGS', str(BASE / 'embeddings'))   # raw DepMap / GenePT files
os.makedirs(R, exist_ok=True)
if os.path.exists(f'{R}/cache.pkl'):          # written by 01_cache_means.py
    C = pickle.load(open(f'{R}/cache.pkl', 'rb'))
    M, N, TOP, CN = C['means'], C['ncell'], C['top_de'], C['cond_name']
    x0 = M['ctrl']

def single_mean(g):
    cs = [c for c in (f'{g}+ctrl', f'ctrl+{g}') if c in M]; w = np.array([N[c] for c in cs], float)
    return sum(M[c] * wi for c, wi in zip(cs, w)) / w.sum()

def fit_scale(train_conds):
    """Global shrinkage c in x0 + c*(dA+dB), fitted by least squares on TRAIN doubles only."""
    num = den = 0.0
    for c in train_conds:
        if 'ctrl' in c: continue
        a, b = c.split('+'); s_ = (single_mean(a) - x0) + (single_mean(b) - x0); num += (M[c] - x0) @ s_; den += s_ @ s_
    return float(num / den)

def _corr(f, u, v):   # [修改 2026-11-10] 容差 > 0 改为 > 1e-9，避免浮点误差让常数预测算出假相关
    return float(f(u, v)[0]) if np.std(u) > 1e-9 and np.std(v) > 1e-9 else 0.0   # constant prediction (e.g. additive) -> 0; tolerance avoids float noise (~1e-17)

def pair_metrics(pred, c, gidx, cs=1.0):
    obs = M[c]; de = np.array([gidx[g] for g in TOP[CN[c]]])
    a, b = c.split('+'); add_ref = x0 + (single_mean(a) - x0) + (single_mean(b) - x0)
    na = np.argsort(-np.abs(obs - add_ref))[:20]; d_o, d_p = obs - x0, pred - x0
    res_o, res_p = obs - add_ref, pred - add_ref          # measured vs predicted non-additive residual
    ref2 = x0 + cs * (add_ref - x0); r2_o, r2_p = obs - ref2, pred - ref2   # residual beyond the best trivial shrinkage
    return dict(mse_de20=float(((pred - obs)[de] ** 2).mean()), mse_nonadd20=float(((pred - obs)[na] ** 2).mean()),
                mse_all=float(((pred - obs) ** 2).mean()),
                dpearson_de20=_corr(pearsonr, d_p[de], d_o[de]), dpearson_all=_corr(pearsonr, d_p, d_o),
                # metrics that an "average perturbation effect" predictor cannot game:
                resid_pearson=_corr(pearsonr, res_p, res_o), resid_spearman=_corr(spearmanr, res_p, res_o),
                obs_mag=float(np.linalg.norm(res_o)), pred_mag=float(np.linalg.norm(res_p)),
                resid2_pearson=_corr(pearsonr, r2_p, r2_o), resid2_spearman=_corr(spearmanr, r2_p, r2_o),
                obs_mag2=float(np.linalg.norm(r2_o)), pred_mag2=float(np.linalg.norm(r2_p)))
