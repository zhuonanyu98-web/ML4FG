import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, scipy.sparse as sp, pickle
from gears import PertData
import sys; sys.path.insert(0, 'code'); from common import D
p = PertData(D); p.load(data_path=D+'/norman')
ad = p.adata
X = ad.X
print(type(X), X.dtype, X.shape, 'max', X.max())
cond = ad.obs.condition.values
conds = sorted(set(cond))
means = {}; split_half = {}; ncell = {}
rng = np.random.default_rng(0)
for c in conds:
    idx = np.where(cond==c)[0]
    m = np.asarray(X[idx].mean(0)).ravel(); means[c]=m; ncell[c]=len(idx)
    perm = rng.permutation(idx); h=len(perm)//2
    split_half[c]=(np.asarray(X[perm[:h]].mean(0)).ravel(), np.asarray(X[perm[h:]].mean(0)).ravel())
genes = ad.var.gene_name.values
pickle.dump(dict(means=means, split_half=split_half, ncell=ncell, genes=genes,
    top_de=dict(ad.uns['top_non_dropout_de_20']), cond_name=dict(zip(ad.obs.condition, ad.obs.condition_name)),
    n_cells=ad.n_obs), open('results/cache.pkl','wb'))
print('cached', len(conds), 'conditions; total cells', ad.n_obs)
print('sample de key', list(ad.uns['top_non_dropout_de_20'].keys())[:3])
