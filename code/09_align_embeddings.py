import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, 'code')
from common import D
from gears import PertData
p = PertData(D); p.load(data_path=D + '/norman')
genes = list(p.adata.var['gene_name'].values)      # 5,045 gene symbols, GEARS order
perts = list(p.pert_names)                          # perturbed genes, GEARS order
from common import EMB

def align(table, names):
    """table: DataFrame (genes x dims). Missing genes get the mean embedding."""
    table = table[~table.index.duplicated()]
    mean = table.values.mean(0)
    found = np.array([n in table.index for n in names])
    X = np.stack([table.loc[n].values if f else mean for n, f in zip(names, found)]).astype('float32')
    return X, found

out = {}
dm = pd.read_csv(f'{EMB}/CRISPRGeneEffect.csv', index_col=0)
dm.columns = [c.split(' (')[0] for c in dm.columns]
dm = dm.loc[:, ~dm.columns.duplicated()].T                       # genes x cell lines
arr = dm.values.astype(float); rm = np.nanmean(arr, 1)
ii = np.where(np.isnan(arr)); arr[ii] = rm[ii[0]]                # fill NaN with the gene's own mean
dm = pd.DataFrame(arr, index=dm.index).dropna()                  # drop genes with no data at all
out['depmap'] = dm
gp = pickle.load(open(f'{EMB}/GenePT_gene_embedding_ada_text.pickle', 'rb'))
out['genept'] = pd.DataFrame.from_dict(gp, orient='index')

save = {}
for name, tab in out.items():
    Xg, fg = align(tab, genes); Xp, fp = align(tab, perts)
    print(f'{name}: dim {tab.shape[1]} | coverage genes {fg.mean():.1%} ({fg.sum()}/{len(genes)}), perts {fp.mean():.1%} ({fp.sum()}/{len(perts)})')
    print('  perturbed genes missing:', [n for n, f in zip(perts, fp) if not f])
    save.update({f'{name}_genes': Xg, f'{name}_perts': Xp, f'{name}_genes_found': fg, f'{name}_perts_found': fp})
np.savez('results/aligned_embeddings.npz', gene_order=np.array(genes), pert_order=np.array(perts), **save)
print('saved results/aligned_embeddings.npz')
