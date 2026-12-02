import warnings; warnings.filterwarnings('ignore')
import sys; sys.path.insert(0, 'code')
from common import *
import scipy.sparse as sp
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from gears import PertData
p = PertData(D); p.load(data_path=D + '/norman'); ad = p.adata
print(ad); print('layers:', list(ad.layers.keys()))
X, L = ad.X, ad.layers['counts']
for name, m in [('X (log-normalised)', X), ('layers[counts]', L)]:
    mm = m[:2000].toarray() if sp.issparse(m) else np.asarray(m[:2000])
    print(name, 'min', mm.min(), 'max', mm.max(), 'integer-valued:', bool(np.allclose(mm, np.round(mm))))
cond = ad.obs.condition.values
kind = np.where(cond == 'ctrl', 'control', np.where(np.char.find(cond.astype(str), 'ctrl') >= 0, 'single', 'double'))
Lc = L.tocsr() if sp.issparse(L) else sp.csr_matrix(L)
tot = np.asarray(Lc.sum(1)).ravel(); ng = np.asarray((Lc > 0).sum(1)).ravel()
df = pd.DataFrame(dict(kind=kind, cond=cond, total_counts=tot, n_genes=ng))
print(df.groupby('kind')[['total_counts', 'n_genes']].describe().T.round(1).to_string())
pc = df.groupby('cond').agg(n=('n_genes', 'size'), med_counts=('total_counts', 'median'), med_genes=('n_genes', 'median'))
print('conditions with <100 cells:', int((pc.n < 100).sum()), '| of', len(pc), '; min', pc.n.min())
print('median counts per cell across conditions: min/median/max', pc.med_counts.min().round(0), pc.med_counts.median().round(0), pc.med_counts.max().round(0))
print('conditions whose median counts deviate >30% from the global median:', int((np.abs(pc.med_counts / pc.med_counts.median() - 1) > .3).sum()))
df.to_csv(f'{R}/cell_qc.csv', index=False); pc.to_csv(f'{R}/condition_qc.csv')
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
for k in ['control', 'single', 'double']:
    ax[0].hist(np.log10(df[df.kind == k].total_counts + 1), bins=50, alpha=.5, density=True, label=k)
    ax[1].hist(df[df.kind == k].n_genes, bins=50, alpha=.5, density=True, label=k)
ax[0].set_xlabel('log10(total UMI counts per cell)'); ax[1].set_xlabel('genes detected per cell (of 5,045)'); ax[0].legend(fontsize=8)
ax[2].scatter(pc.n, pc.med_counts, s=10); ax[2].set_xlabel('cells in condition'); ax[2].set_ylabel('median UMI per cell')
ax[0].set_title('Library size'); ax[1].set_title('Detected genes'); ax[2].set_title('Per-condition depth vs. cell count')
plt.tight_layout(); plt.savefig('figures/fig0_qc.png', dpi=160)
