import warnings, sys; warnings.filterwarnings('ignore'); sys.path.insert(0, 'code')
import numpy as np, pandas as pd, pickle, json
from scipy.stats import pearsonr
from gears import PertData
from common import D
C = pickle.load(open('results/cache.pkl','rb'))
M, N, genes, TOP, CN = C['means'], C['ncell'], C['genes'], C['top_de'], C['cond_name']
x0 = M['ctrl']
from common import pair_metrics, single_mean as _sm, fit_scale
p = PertData(D); p.load(data_path=D+'/norman')
gidx = {g:i for i,g in enumerate(p.adata.var.index)}
rows=[]; splits={}
for seed in range(1,6):
    p.prepare_split(split='simulation', seed=seed, train_gene_set_size=0.75)
    test = [c for c in p.set2conditions['test'] if 'ctrl' not in c]
    sub = {c:k for k,v in p.subgroup['test_subgroup'].items() for c in v}
    splits[seed]=dict(train=p.set2conditions['train'], val=p.set2conditions['val'], test=p.set2conditions['test'], sub=sub)
    trd = [c for c in p.set2conditions['train'] if 'ctrl' not in c]
    trs = [c for c in p.set2conditions['train'] if 'ctrl' in c and c != 'ctrl']
    num = den = 0.0
    for c in trd:
        a_, b_ = c.split('+'); s_ = (_sm(a_) - x0) + (_sm(b_) - x0); num += (M[c] - x0) @ s_; den += s_ @ s_
    cscale = fit_scale(p.set2conditions['train']); mean_eff = np.mean([M[c] - x0 for c in trd + trs], 0)   # fitted on TRAIN conditions only
    # [修改 2026-11-10] 新增：只用训练集单基因效应的 additive baseline（问题 1）
    # genes whose single perturbation is in the TRAIN split (same rule as delta_avail in 06_train.py / Model B)
    seen = {g for c in trs for g in c.split('+') if g != 'ctrl'}
    mean_single = np.mean([_sm(g) - x0 for g in seen], 0)
    print('seed', seed, 'scaled-additive coefficient c =', round(float(cscale), 3), flush=True)
    for c in test:
        a,b=c.split('+'); 
        add_ = (_sm(a)-x0)+(_sm(b)-x0)
        # [修改 2026-11-10] 新增 additive_train_zero / additive_train_mean
        # 'additive' uses the measured single effects of BOTH genes, incl. singles held out in val/test (oracle reference,
        # as in Ahlmann-Eltze et al.). The train-only versions use only singles in the TRAIN split, like Model B:
        add_tr0 = sum((_sm(g) - x0) if g in seen else 0 * x0 for g in (a, b))          # unseen single -> 0
        add_trm = sum((_sm(g) - x0) if g in seen else mean_single for g in (a, b))      # unseen single -> mean train single
        preds={'no_change':x0.copy(), 'additive':x0+add_, 'scaled_additive':x0+cscale*add_, 'mean_effect':x0+mean_eff,
               'additive_train_zero':x0+add_tr0, 'additive_train_mean':x0+add_trm}
        for name,pr in preds.items():
            rows.append(dict(seed=seed,pair=c,subgroup=sub.get(c,'?'),model=name,**pair_metrics(pr,c,gidx,cs=cscale)))
    print(seed, {k:len(v) for k,v in p.set2conditions.items()}, pd.Series([sub.get(c) for c in test]).value_counts().to_dict(), flush=True)
R=pd.DataFrame(rows); R.to_csv('results/baselines_per_pair.csv',index=False)
pickle.dump(splits,open('results/splits.pkl','wb'))
pd.set_option('display.width',200)
print(R.groupby(['model','subgroup'])[['mse_de20','mse_nonadd20','dpearson_de20','resid_pearson','resid2_pearson']].mean().round(4))
print(R.groupby(['model'])[['mse_de20','mse_nonadd20','dpearson_de20','resid_pearson','resid2_pearson']].mean().round(4))
