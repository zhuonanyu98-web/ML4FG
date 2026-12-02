import warnings; warnings.filterwarnings('ignore')
import sys, time, argparse, json, torch, numpy as np, pandas as pd
sys.path.insert(0, 'code')
from common import *
from copy import deepcopy
from gears import PertData, GEARS
from gears.inference import evaluate, compute_metrics
from gears.utils import loss_fct
from gears.model import GEARS_Model
from variants import VariantModel
ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True, choices=['gears', 'A', 'B', 'AB'])
ap.add_argument('--seed', type=int, default=1); ap.add_argument('--epochs', type=int, default=5)
ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--lam_r', type=float, default=1e-3)
ap.add_argument('--attn_wd', type=float, default=None, help='weight decay of the Set-Transformer parameters (set_agg.*); default: same as everything else (5e-4)')
ap.add_argument('--suffix', default='', help='appended to the model name in every output file, e.g. _nowd')
ap.add_argument('--lr_step', type=int, default=1, help='halve the learning rate every this many epochs (default 1 = as in the interim results; 5 = slower decay)')
ap.add_argument('--smoke', action='store_true', help='short test: print the attention query norms every epoch, then stop (no test evaluation, no result files, no checkpoint)')
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
tag = f'{a.variant}{a.suffix}_seed{a.seed}'
p = PertData(D); p.load(data_path=D + '/norman'); p.prepare_split(split='simulation', seed=a.seed, train_gene_set_size=0.75)
p.get_dataloader(batch_size=32, test_batch_size=128)
g = GEARS(p, device=a.device); g.model_initialize(hidden_size=64)
gidx = {x: i for i, x in enumerate(p.adata.var.index)}
cfg = dict(g.config)
if a.variant != 'gears':
    nper, G = g.num_perts, g.num_genes
    dt = torch.zeros(nper, G); da = torch.zeros(nper, dtype=torch.bool)
    tr = [c for c in p.set2conditions['train'] if 'ctrl' in c and c != 'ctrl']
    for gene in {x for c in tr for x in c.split('+') if x != 'ctrl'}:
        if gene in g.pert_list:
            k = g.pert_list.index(gene); dt[k] = torch.tensor(single_mean(gene) - x0); da[k] = True   # train-only singles? see note
    # only genes whose single was in the TRAIN split count as observed
    cfg.update(attn=a.variant in ('A', 'AB'), resid=a.variant in ('B', 'AB'), delta_table=dt, delta_avail=da)
    print('observed single shifts available for', int(da.sum()), 'of', nper, 'perts', flush=True)
    g.model = VariantModel(cfg).to(a.device)
g.best_model = deepcopy(g.model)
print(tag, 'params', sum(x.numel() for x in g.model.parameters()), flush=True)
attn_params = [p_ for n_, p_ in g.model.named_parameters() if n_.startswith('set_agg.')]
if a.attn_wd is not None and attn_params:        # separate weight decay for the attention layers (models A and A+B)
    rest = [p_ for n_, p_ in g.model.named_parameters() if not n_.startswith('set_agg.')]
    opt = torch.optim.Adam([dict(params=rest, weight_decay=5e-4), dict(params=attn_params, weight_decay=a.attn_wd)], lr=1e-3)
else:
    opt = torch.optim.Adam(g.model.parameters(), lr=1e-3, weight_decay=5e-4)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=a.lr_step, gamma=0.5)
tl, vl = p.dataloader['train_loader'], p.dataloader['val_loader']
best, log = np.inf, []
def attn_norms():                               # norms of the q, k, v projections of both attention layers
    out = []
    for nm in ('sab_att', 'pma_att'):
        W = getattr(g.model.set_agg, nm).in_proj_weight; H_ = W.shape[1]
        out.append(nm[:3] + ' ' + ' '.join(f'{W[i * H_:(i + 1) * H_].norm().item():.2e}' for i in range(3)))
    return ' | '.join(out)
if a.smoke and hasattr(g.model, 'set_agg'): print(f'{tag} iter 0 attention projection norms (q, k, v): {attn_norms()}', flush=True)
for ep in range(a.epochs):
    g.model.train(); t0 = time.time(); run = 0.0
    for st, b in enumerate(tl):
        b.to(a.device); opt.zero_grad(); pred = g.model(b)
        loss = loss_fct(pred, b.y, b.pert, ctrl=g.ctrl_expression, dict_filter=g.dict_filter, direction_lambda=g.config['direction_lambda'])
        if getattr(g.model, 'last_r', None) is not None: loss = loss + a.lam_r * g.model.last_r.pow(2).mean()
        loss.backward(); torch.nn.utils.clip_grad_value_(g.model.parameters(), 1.0); opt.step(); run += loss.item()
        if a.smoke and hasattr(g.model, 'set_agg') and st % 100 == 99: print(f'{tag} epoch {ep+1} iter {st+1} attention projection norms (q, k, v): {attn_norms()}', flush=True)
        if st % 100 == 0: print(f'{tag} ep{ep+1} step{st}/{len(tl)} loss {loss.item():.4f} {time.time()-t0:.0f}s', flush=True)
    sched.step()
    if a.smoke:                                 # smoke test: no validation pass (it ran out of memory on the 12 GB Colab runtime)
        if hasattr(g.model, 'set_agg'): print(f'{tag} EPOCH {ep+1} END attention projection norms (q, k, v): {attn_norms()}', flush=True)
        continue
    vm, _ = compute_metrics(evaluate(vl, g.model, False, a.device))
    print(f'{tag} EPOCH {ep+1} train_loss {run/len(tl):.4f} val_mse {vm["mse"]:.4f} val_mse_de {vm["mse_de"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
    log.append(dict(epoch=ep + 1, train_loss=run / len(tl), val_mse=vm['mse'], val_mse_de=vm['mse_de']))
    if hasattr(g.model, 'set_agg'):               # are the attention query/key projections still alive?
        qn = {}
        for nm in ('sab_att', 'pma_att'):
            Wq = getattr(g.model.set_agg, nm).in_proj_weight; H_ = Wq.shape[1]
            qn[nm] = (Wq[:H_].norm().item(), Wq[H_:2 * H_].norm().item(), Wq[2 * H_:].norm().item())
        print(f'{tag} EPOCH {ep+1} attention projection norms (q, k, v): sab ' + ' '.join(f'{x:.2e}' for x in qn['sab_att']) + ' | pma ' + ' '.join(f'{x:.2e}' for x in qn['pma_att']), flush=True)
        log[-1].update(sab_q=qn['sab_att'][0], sab_k=qn['sab_att'][1], sab_v=qn['sab_att'][2], pma_q=qn['pma_att'][0], pma_k=qn['pma_att'][1], pma_v=qn['pma_att'][2])
    if vm['mse_de'] < best:
        best = vm['mse_de']; g.best_model = deepcopy(g.model)
        if not a.smoke: torch.save(g.best_model.state_dict(), f'{R}/{tag}.pt')
if a.smoke: print('SMOKE TEST DONE', tag, flush=True); sys.exit(0)
pd.DataFrame(log).to_csv(f'{R}/{tag}_trainlog.csv', index=False)
res = evaluate(p.dataloader['test_loader'], g.best_model, False, a.device)
cats = res['pert_cat']; sub = {c: k for k, v in p.subgroup['test_subgroup'].items() for c in v}
preds = {c: res['pred'][cats == c].mean(0) for c in set(cats)}
np.savez(f'{R}/{tag}_testpreds.npz', **{c: v for c, v in preds.items()})
cscale = fit_scale(p.set2conditions['train'])
rows = [dict(seed=a.seed, pair=c, subgroup=sub.get(c, '?'), model=a.variant + a.suffix, **pair_metrics(v, c, gidx, cs=cscale)) for c, v in preds.items() if 'ctrl' not in c]
df = pd.DataFrame(rows); df.to_csv(f'{R}/{tag}_test.csv', index=False)
print(df.groupby('subgroup')[['mse_de20', 'mse_nonadd20', 'dpearson_de20', 'dpearson_all']].mean().round(4), flush=True)
print('DONE', tag, flush=True)
