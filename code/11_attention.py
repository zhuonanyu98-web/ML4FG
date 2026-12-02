"""Attention interpretability for models A and A+B (proposal, evaluation point 4).

Question: does the Set-Transformer pooling attention (PMA step) put more weight on the gene that DOMINATES the
double-perturbation profile?

Dominance: the double profile is regressed on the two single profiles (coefficients c1, c2, stored in
results/pair_nonadditivity.csv by 02_eda_baselines.py); the gene with the larger coefficient dominates.
This is a heuristic version of the dominance idea in Norman et al. 2019, not their formal definition.

Statistics (per variant, per pair set, for held-out pairs and for all pairs):
  * AUROC of the attention weight for "dominant gene" vs "other gene", compared with a permutation null in which,
    inside every pair, the label "dominant" is swapped between the two genes with probability 1/2.
  * win rate = fraction of pairs where the dominant gene receives the larger attention weight.
  * the same two numbers for a trivial scorer, the size of the gene's single-perturbation effect ||mu_g - mu_ctrl||,
    because dominant genes tend to be the ones with the stronger single effect; attention has to beat that to say more.
Attention weights depend only on the two perturbation embeddings (not on the cell), so one forward pass per pair is
enough.  Only the PMA pooling attention is read out (averaged over heads); the SAB self-attention is not.

Needs: results/<variant>_seed<k>.pt (saved by 06_train.py), results/pair_nonadditivity.csv, the Norman data.
Run:  for each seed k:  python 11_attention.py --device cpu --stage weights --seeds k
      then:           python 11_attention.py --stage stats
(--stage all does both in one process; needs more memory.)
"""
import warnings; warnings.filterwarnings('ignore')
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from scipy.stats import rankdata
from common import *                      # D (data dir), R (results dir), M, x0, single_mean
from gears import PertData, GEARS
from variants import VariantModel
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
ap.add_argument('--variants', nargs='+', default=['A_nowd', 'AB_nowd'])
ap.add_argument('--min_diff', type=float, default=0.3, help='min |c1-c2| for the larger pair sets')
ap.add_argument('--perms', type=int, default=10000)
ap.add_argument('--stage', choices=['all', 'weights', 'stats'], default='all', help='weights: compute attention weights for the given seeds; stats: pool all per-seed files and compute the statistics')
a = ap.parse_args()
FIG = os.path.join(os.path.dirname(os.path.abspath(R)), 'figures'); os.makedirs(FIG, exist_ok=True)

pairs = pd.read_csv(f'{R}/pair_nonadditivity.csv')
pairs['diff'] = (pairs.c1 - pairs.c2).abs()
pairs['dom'] = np.where(pairs.c1 > pairs.c2, pairs.a, pairs.b)
sets = {'epistatic (7 pairs, main)': set(pairs[pairs.type == 'dominant (epistatic)'].pair),
        f'noise>=2x & |c1-c2|>={a.min_diff}': set(pairs[(pairs.ratio >= 2) & (pairs['diff'] >= a.min_diff)].pair),
        f'any pair, |c1-c2|>={a.min_diff}': set(pairs[pairs['diff'] >= a.min_diff].pair)}
print({k: len(v) for k, v in sets.items()}, flush=True)

# ---------- 1. attention weights of every trained A / A+B model, for every double perturbation ----------
# One file per seed (attention_nowd_per_gene_seed<k>.csv); existing files are skipped, so a run can be resumed. Each seed can be run in
# its own process (--stage weights --seeds k) to keep memory low: building the co-expression graph of a new split on top of an
# already loaded dataset can exhaust the RAM of a free Colab runtime.  --stage stats then pools the per-seed files.
import gc, glob
if a.stage in ('all', 'weights'):
    p = None
    for seed in a.seeds:
        f_seed = f'{R}/attention_nowd_per_gene_seed{seed}.csv'
        if os.path.exists(f_seed): print(f'seed {seed}: {f_seed} exists, skipped', flush=True); continue
        if p is None: p = PertData(D); p.load(data_path=D + '/norman')
        rows = []
        p.prepare_split(split='simulation', seed=seed, train_gene_set_size=0.75)
        p.get_dataloader(batch_size=32, test_batch_size=128)
        g = GEARS(p, device=a.device); g.model_initialize(hidden_size=64)
        where = {c: s_ for s_ in ('train', 'val', 'test') for c in p.set2conditions[s_]}
        pl = g.pert_list
        ok = [r for r in pairs.itertuples() if r.a in pl and r.b in pl]
        idx = [(pl.index(r.a), pl.index(r.b)) for r in ok]
        for v in a.variants:
            f = f'{R}/{v}_seed{seed}.pt'
            assert os.path.exists(f), f'missing {f}'
            cfg = dict(g.config); cfg.update(attn=True, resid=v.startswith('AB'), delta_table=torch.zeros(g.num_perts, g.num_genes),
                                             delta_avail=torch.zeros(g.num_perts, dtype=torch.bool))
            model = VariantModel(cfg).to(a.device); model.load_state_dict(torch.load(f, map_location=a.device)); model.eval()
            W = []
            with torch.no_grad():
                for i in range(0, len(idx), 32):
                    ch = idx[i:i + 32]
                    model._effect(len(ch), [[x, y] for x, y in ch])             # fills model.set_agg.last_w, shape [n, 2]
                    W.append(model.set_agg.last_w.cpu().numpy())
            W = np.concatenate(W)
            for r, w in zip(ok, W):
                for gene, wi, coef in ((r.a, w[0], r.c1), (r.b, w[1], r.c2)):
                    rows.append(dict(variant=v, seed=seed, pair=r.pair, split=where.get(r.pair, '?'), gene=gene, w=float(wi),
                                     dominant=int(r.dom == gene), coef=coef, single_norm=float(np.linalg.norm(single_mean(gene) - x0))))
            print(f'seed {seed} {v}: done ({len(ok)} pairs)', flush=True)
            del model
        pd.DataFrame(rows).to_csv(f_seed, index=False)
        p.dataloader = None; del g; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
if a.stage == 'weights':
    print('weights written. After all seeds are done, run with --stage stats.'); sys.exit(0)
files = sorted(glob.glob(f'{R}/attention_nowd_per_gene_seed*.csv')); assert files, 'no attention_nowd_per_gene_seed*.csv found: run --stage weights first'
df = pd.concat([pd.read_csv(f) for f in files]); df = df[df.seed.isin(a.seeds)]
df.to_csv(f'{R}/attention_nowd_per_gene.csv', index=False)
print('seeds in the statistics:', sorted(df.seed.unique()), flush=True)

# ---------- 2. statistics ----------
rng = np.random.default_rng(0)
def stats(sub, col):
    """sub: rows (pair, gene), two per pair, one of them dominant. Returns AUROC / win rate with permutation p and bootstrap CI."""
    S = []
    for _, grp in sub.groupby('pair'):
        if len(grp) == 2 and grp.dominant.sum() == 1:
            S.append((grp[grp.dominant == 1][col].iloc[0], grp[grp.dominant == 0][col].iloc[0]))
    S = np.array(S); n = len(S)
    if n < 3: return None
    win = np.where(np.abs(S[:, 0] - S[:, 1]) <= 1e-9, 0.5, (S[:, 0] > S[:, 1]).astype(float))
    def auroc(T):
        r = rankdata(np.concatenate([T[:, 0], T[:, 1]])); m = len(T)
        return (r[:m].sum() - m * (m + 1) / 2) / (m * m)
    obs = auroc(S)
    r = rankdata(np.concatenate([S[:, 0], S[:, 1]]))
    flip = rng.random((a.perms, n)) < .5                                 # swap the "dominant" label inside each pair
    null = (np.where(flip, r[n:], r[:n]).sum(1) - n * (n + 1) / 2) / (n * n)
    wnull = np.where(flip, 1 - win, win).mean(1)
    bi = rng.integers(0, n, (2000, n)); au_b = np.array([auroc(S[i]) for i in bi]); wi_b = win[bi].mean(1)
    return dict(n_pairs=n, auroc=obs, auroc_lo=np.percentile(au_b, 2.5), auroc_hi=np.percentile(au_b, 97.5),
                p_perm=(1 + (null >= obs - 1e-12).sum()) / (a.perms + 1),
                win_rate=win.mean(), win_lo=np.percentile(wi_b, 2.5), win_hi=np.percentile(wi_b, 97.5),
                p_win=(1 + (wnull >= win.mean() - 1e-12).sum()) / (a.perms + 1),
                mean_abs_dev_from_half=float(np.mean(np.abs(S[:, 0] - 0.5))) if col == 'w' else np.nan)

out = []
for v in a.variants:
    dv = df[df.variant == v]
    for group, dg in (('held-out pairs', dv[dv.split == 'test']), ('all pairs (train+val+test)', dv)):
        agg = dg.groupby(['pair', 'gene']).agg(w=('w', 'mean'), single_norm=('single_norm', 'first'),
                                               dominant=('dominant', 'first')).reset_index()   # mean over the seeds in `group`
        for sname, pset in sets.items():
            sub = agg[agg.pair.isin(pset)]
            for col, label in (('w', 'attention weight'), ('single_norm', 'single-effect size (trivial)')):
                s = stats(sub, col)
                if s: out.append(dict(variant=v, group=group, pair_set=sname, scorer=label, **s))
res = pd.DataFrame(out); res.to_csv(f'{R}/attention_nowd_summary.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(res.round(3).to_string(index=False))

# per-seed view for the main set, so seed-to-seed (and early-checkpoint) differences are visible
ep = df[(df.split == 'test') & df.pair.isin(sets['epistatic (7 pairs, main)'])]
tab = []
for (v, sd), grp in ep.groupby(['variant', 'seed']):
    wins = [(x[x.dominant == 1].w.iloc[0] > x[x.dominant == 0].w.iloc[0]) for _, x in grp.groupby('pair') if len(x) == 2]
    tab.append(dict(variant=v, seed=sd, held_out_epistatic_pairs=len(wins), dominant_gene_gets_more_attention=int(sum(wins))))
pd.DataFrame(tab).to_csv(f'{R}/attention_nowd_per_seed.csv', index=False); print(pd.DataFrame(tab).to_string(index=False))

# figure: attention on the dominant gene for the main set (held-out pairs, mean over seeds)
fig, ax = plt.subplots(1, len(a.variants), figsize=(4.2 * len(a.variants), 3.6), sharey=True)
ax = np.atleast_1d(ax)
for axx, v in zip(ax, a.variants):
    d = ep[ep.variant == v].groupby(['pair', 'gene']).agg(w=('w', 'mean'), dom=('dominant', 'first')).reset_index()
    for pair, grp in d.groupby('pair'):
        if len(grp) == 2: axx.plot([0, 1], [grp[grp.dom == 0].w.iloc[0], grp[grp.dom == 1].w.iloc[0]], 'o-', alpha=.7)
    axx.axhline(.5, c='gray', lw=.7); axx.set_xticks([0, 1]); axx.set_xticklabels(['other gene', 'dominant gene'])
    axx.set_title(f'GEARS+{v}: attention weight', fontsize=9)
ax[0].set_ylabel('PMA attention weight (held-out pairs)'); plt.tight_layout(); plt.savefig(f'{FIG}/attention_nowd_dominance.png', dpi=160)
print('saved: attention_nowd_per_gene.csv, attention_nowd_summary.csv, attention_nowd_per_seed.csv, figures/attention_nowd_dominance.png')
