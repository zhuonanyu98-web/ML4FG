import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, pickle, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import pearsonr
C = pickle.load(open('results/cache.pkl','rb'))
M, SH, N, genes = C['means'], C['split_half'], C['ncell'], C['genes']
x0 = M['ctrl']
def single_mean(g):
    a, b = f'{g}+ctrl', f'ctrl+{g}'
    cs = [c for c in (a,b) if c in M]
    w = np.array([N[c] for c in cs],float)
    return sum(M[c]*wi for c,wi in zip(cs,w))/w.sum(), int(w.sum())
doubles = [c for c in M if 'ctrl' not in c]
singles = sorted({g for c in M if 'ctrl' in c and c!='ctrl' for g in c.split('+') if g!='ctrl'})
print('singles',len(singles),'doubles',len(doubles))
S = {g:single_mean(g) for g in singles}
# ---- cells per perturbation
rows=[]
for c in M:
    if c=='ctrl': continue
    rows.append(dict(cond=c, kind='single' if 'ctrl' in c else 'double', n=N[c]))
cdf = pd.DataFrame(rows)
sing_n = {g:S[g][1] for g in singles}
print(cdf.groupby('kind').n.describe())
print('single (merged X+ctrl & ctrl+X) cells:', pd.Series(sing_n).describe().to_dict())
print('ctrl cells', N['ctrl'], 'total', C['n_cells'])
# ---- non-additivity
def dvec(c): return M[c]-x0
recs=[]
for c in doubles:
    a,b = c.split('+')
    if a not in S or b not in S: continue
    da, db, dab = S[a][0]-x0, S[b][0]-x0, M[c]-x0
    add = da+db; res = dab-add
    # noise of residual from split-half
    def hd(cn): h1,h2=SH[cn]; return np.linalg.norm(h1-h2)/2
    sa = [SH[k] for k in (f'{a}+ctrl',f'ctrl+{a}') if k in SH]; sb=[SH[k] for k in (f'{b}+ctrl',f'ctrl+{b}') if k in SH]
    na = np.sqrt(sum(np.linalg.norm(h1-h2)**2/4 for h1,h2 in sa)/len(sa)**2)
    nb = np.sqrt(sum(np.linalg.norm(h1-h2)**2/4 for h1,h2 in sb)/len(sb)**2)
    noise = np.sqrt(hd(c)**2+na**2+nb**2)
    A = np.stack([da,db],1); coef,_,_,_ = np.linalg.lstsq(A,dab,rcond=None)
    pred = A@coef; r2 = 1-((dab-pred)**2).sum()/((dab**2).sum()+1e-12)
    recs.append(dict(pair=c,a=a,b=b,n_cells=N[c], resid_norm=np.linalg.norm(res), noise_norm=noise,
        ratio=np.linalg.norm(res)/noise, dab_norm=np.linalg.norm(dab), add_norm=np.linalg.norm(add),
        mag_ratio=np.linalg.norm(dab)/(np.linalg.norm(add)+1e-12), c1=coef[0], c2=coef[1], r2=r2,
        mse_all=float((res**2).mean())))
P = pd.DataFrame(recs)
def itype(r):
    if r.ratio<2: return 'additive-like (within noise)'
    if r.r2<0.5: return 'neomorphic / poorly explained'
    if r.c1>1.3 and r.c2>1.3: return 'synergistic'
    if abs(r.c1-r.c2)>0.6: return 'dominant (epistatic)'
    if r.c1<0.7 and r.c2<0.7: return 'buffering'
    return 'other non-additive'
P['type']=P.apply(itype,axis=1)
P.to_csv('results/pair_nonadditivity.csv',index=False)
print(P.type.value_counts()); print(P[['ratio','mag_ratio','r2']].describe())
print('pairs ratio>=2:', (P.ratio>=2).sum(), 'of', len(P))
# gene-level (which genes carry non-additivity, across pairs)
G = np.stack([ (M[r.pair]-x0)-((S[r.a][0]-x0)+(S[r.b][0]-x0)) for r in P.itertuples()])
gscore = np.abs(G).mean(0); gdf = pd.DataFrame(dict(gene=genes, mean_abs_nonadd=gscore)).sort_values('mean_abs_nonadd',ascending=False)
gdf.to_csv('results/gene_nonadditivity.csv',index=False); print(gdf.head(10))
top20_share = np.sort(np.abs(G),1)[:,::-1][:,:20].sum(1)/np.abs(G).sum(1)
print('median share of total |non-additivity| in top 20 genes:', np.median(top20_share))
# ---- figures
fig,ax=plt.subplots(1,3,figsize=(14,3.8))
ax[0].hist(cdf[cdf.kind=='single'].n,bins=20,alpha=.7,label='single (X+ctrl / ctrl+X)'); ax[0].hist(cdf[cdf.kind=='double'].n,bins=20,alpha=.7,label='double')
ax[0].set_xlabel('cells per condition'); ax[0].set_ylabel('conditions'); ax[0].legend(fontsize=8); ax[0].set_title('Cells per perturbation')
ax[1].hist(P.ratio,bins=30,color='C2'); ax[1].axvline(2,ls='--',c='k'); ax[1].set_xlabel('||non-additive residual|| / noise'); ax[1].set_title('Non-additivity vs. noise (131 pairs)' if len(P)==131 else f'Non-additivity vs. noise ({len(P)} pairs)')
ax[2].scatter(P.c1,P.c2,c=(P.ratio>=2),cmap='coolwarm',s=18); ax[2].axhline(1,c='gray',lw=.5); ax[2].axvline(1,c='gray',lw=.5)
ax[2].set_xlabel('coef. of gene A single profile'); ax[2].set_ylabel('coef. of gene B'); ax[2].set_title('Double ≈ c1·δA + c2·δB'); ax[2].set_xlim(-1,3); ax[2].set_ylim(-1,3)
plt.tight_layout(); plt.savefig('figures/fig1_eda.png',dpi=160); plt.close()
fig,ax=plt.subplots(figsize=(6,3.2)); vc=P.type.value_counts(); ax.barh(vc.index[::-1],vc.values[::-1],color='C0'); ax.set_xlabel('number of pairs'); ax.set_title('Interaction types (heuristic)')
plt.tight_layout(); plt.savefig('figures/fig2_types.png',dpi=160); plt.close()
