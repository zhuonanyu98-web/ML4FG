import sys; sys.path.insert(0, 'code')
import numpy as np
from common import D
from gears import PertData
p = PertData(D); p.load(data_path=D + '/norman')
z = np.load('results/aligned_embeddings.npz', allow_pickle=True)
perts = [str(x) for x in z['pert_order']]
norman = sorted({g for c in p.adata.obs.condition.unique() for g in c.split('+') if g != 'ctrl'})
idx = [perts.index(g) for g in norman if g in perts]
print(len(norman), 'perturbed genes in Norman;', len(idx), 'found in the GEARS pert list')
for name in ['depmap', 'genept']:
    f = z[f'{name}_perts_found'][idx]
    print(f'{name}: coverage on the Norman perturbed genes = {f.mean():.1%} ({f.sum()}/{len(f)}); missing:', [perts[i] for i, ok in zip(idx, f) if not ok])
