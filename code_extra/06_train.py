import warnings; warnings.filterwarnings('ignore')
import os, sys, time, argparse, json, torch, numpy as np, pandas as pd   # [修改 2026-11-29] 加 os
sys.path.insert(0, 'code')
from common import *
from copy import deepcopy
from gears import PertData, GEARS
from gears.inference import evaluate, compute_metrics
from gears.utils import loss_fct
from gears.model import GEARS_Model
from variants import VariantModel
from go_cache import patch_gears_go_graph; patch_gears_go_graph(D)   # [修改 2026-11-29] GO 图改为读缓存，避免免费 Colab 内存不够（exit 137）；结果与原实现逐行相同

def evaluate_means(loader, model, device):   # [修改 2026-11-30] 省内存版 evaluate：按条件累加均值，不再把每个细胞的预测都存下来
    """Same quantities GEARS' evaluate+compute_metrics use (per-condition mean of pred/truth over cells, on all genes and on
    the condition's DE genes), accumulated on the fly. Avoids holding n_cells x n_genes arrays (several GB on the val/test
    sets), which got the process killed (exit -9) on 12.7 GB Colab machines."""
    model.eval(); model.to(device)
    S = {}   # cond -> [n, sum_pred, sum_truth, sum_pred_de, sum_truth_de]
    with torch.no_grad():
        for batch in loader:
            batch.to(device); p = model(batch); t = batch.y
            for i, c in enumerate(batch.pert):
                de = batch.de_idx[i]
                if c not in S:
                    S[c] = [0, torch.zeros(p.shape[1], dtype=torch.float64, device=p.device),
                            torch.zeros(p.shape[1], dtype=torch.float64, device=p.device),
                            torch.zeros(len(de), dtype=torch.float64, device=p.device),
                            torch.zeros(len(de), dtype=torch.float64, device=p.device)]
                a = S[c]; a[0] += 1; a[1] += p[i]; a[2] += t[i]; a[3] += p[i, de]; a[4] += t[i, de]
    return {c: tuple((x / a[0]).cpu().numpy() for x in a[1:]) for c, a in S.items()}

def metrics_from_means(means):   # [修改 2026-11-30] 和 gears.inference.compute_metrics 的 mse / mse_de 定义相同
    mse = [float(((mp - mt) ** 2).mean()) for c, (mp, mt, _, _) in means.items()]
    mse_de = [float(((dp - dt) ** 2).mean()) for c, (_, _, dp, dt) in means.items() if c != 'ctrl']
    return dict(mse=float(np.mean(mse)), mse_de=float(np.mean(mse_de)))

ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True, choices=['gears', 'A', 'B', 'AB'])
ap.add_argument('--seed', type=int, default=1); ap.add_argument('--epochs', type=int, default=5)
ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--lam_r', type=float, default=1e-3)
# [修改 2026-11-29] 学习率调度可选（默认 step1 = 原 GEARS 设置）；结果可写到单独的文件夹，不覆盖中期结果
ap.add_argument('--sched', default='step1', choices=['step1', 'step5', 'cosine', 'const'],
                help='step1: lr halves every epoch (GEARS default); step5: halves every 5 epochs; cosine: cosine decay over all epochs; const: constant lr')   # [修改 2026-11-30] 加 const
ap.add_argument('--outdir', default=None, help='where to write per-run outputs (default: results/)')
ap.add_argument('--init_seed', type=int, default=None,   # [修改 2026-11-30] 同一个划分换初始化：划分仍由 --seed 决定，模型初始化和 batch 顺序由 --init_seed 决定；不给则和原来完全一样
                help='seed for model init + batch order (default: same as --seed, i.e. original behaviour)')
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
tag = f'{a.variant}_seed{a.seed}' + (f'_init{a.init_seed}' if a.init_seed is not None else '')   # [修改 2026-11-30]
OUT = a.outdir or R; os.makedirs(OUT, exist_ok=True)   # [修改 2026-11-29]
import scanpy as _sc; _read_h5ad = _sc.read_h5ad   # [修改 2026-11-30] h5ad 里有一个 1.8 GB 的稠密 layers['counts']，GEARS 和我们的代码都不用；
def _read_h5ad_no_layers(*args, **kw):            # 读进来后立刻删掉，常驻内存少 1.8 GB（12.7 GB 的 Colab 上原来会 exit -9）
    ad = _read_h5ad(*args, **kw)
    for k in list(ad.layers.keys()): del ad.layers[k]
    return ad
_sc.read_h5ad = _read_h5ad_no_layers
p = PertData(D); p.load(data_path=D + '/norman'); p.prepare_split(split='simulation', seed=a.seed, train_gene_set_size=0.75)
p.get_dataloader(batch_size=32, test_batch_size=128)
if a.init_seed is not None: torch.manual_seed(a.init_seed); np.random.seed(a.init_seed)   # [修改 2026-11-30] 划分已固定，之后的随机性（初始化、batch 顺序）换成 init_seed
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
opt = torch.optim.Adam(g.model.parameters(), lr=1e-3, weight_decay=5e-4)
# [修改 2026-11-29] 原来固定为 StepLR(step_size=1, gamma=0.5)：到第 10 个 epoch lr 只剩约 1e-6，后面的 epoch 基本不再学习
if a.sched == 'step1': sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
elif a.sched == 'step5': sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
elif a.sched == 'const': sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=1.0)   # [修改 2026-11-30] 恒定学习率
else: sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
print(tag, 'sched', a.sched, 'lam_r', a.lam_r, 'init_seed', a.init_seed, 'outdir', OUT, flush=True)   # [修改 2026-11-30] 多打印两个参数
tl, vl = p.dataloader['train_loader'], p.dataloader['val_loader']
best, log = np.inf, []
for ep in range(a.epochs):
    g.model.train(); t0 = time.time(); run = 0.0
    for st, b in enumerate(tl):
        b.to(a.device); opt.zero_grad(); pred = g.model(b)
        loss = loss_fct(pred, b.y, b.pert, ctrl=g.ctrl_expression, dict_filter=g.dict_filter, direction_lambda=g.config['direction_lambda'])
        if getattr(g.model, 'last_r', None) is not None: loss = loss + a.lam_r * g.model.last_r.pow(2).mean()
        loss.backward(); torch.nn.utils.clip_grad_value_(g.model.parameters(), 1.0); opt.step(); run += loss.item()
        if st % 100 == 0: print(f'{tag} ep{ep+1} step{st}/{len(tl)} loss {loss.item():.4f} {time.time()-t0:.0f}s', flush=True)
    lr_ep = opt.param_groups[0]['lr']; sched.step()   # [修改 2026-11-29] 记录本 epoch 用的 lr
    vm = metrics_from_means(evaluate_means(vl, g.model, a.device))   # [修改 2026-11-30] 原来是 compute_metrics(evaluate(...))，数值相同、内存小得多
    print(f'{tag} EPOCH {ep+1} train_loss {run/len(tl):.4f} val_mse {vm["mse"]:.4f} val_mse_de {vm["mse_de"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
    log.append(dict(epoch=ep + 1, lr=lr_ep, train_loss=run / len(tl), val_mse=vm['mse'], val_mse_de=vm['mse_de']))   # [修改 2026-11-29] 加 lr 列
    if vm['mse_de'] < best: best = vm['mse_de']; g.best_model = deepcopy(g.model); torch.save(g.best_model.state_dict(), f'{OUT}/{tag}.pt')   # [修改 2026-11-29] R -> OUT
pd.DataFrame(log).to_csv(f'{OUT}/{tag}_trainlog.csv', index=False)   # [修改 2026-11-29] R -> OUT
tm = evaluate_means(p.dataloader['test_loader'], g.best_model, a.device)   # [修改 2026-11-30] 同上；只需要每个条件的平均预测
sub = {c: k for k, v in p.subgroup['test_subgroup'].items() for c in v}
preds = {c: v[0].astype(np.float32) for c, v in tm.items()}
np.savez(f'{OUT}/{tag}_testpreds.npz', **{c: v for c, v in preds.items()})
cscale = fit_scale(p.set2conditions['train'])
rows = [dict(seed=a.seed, init_seed=a.init_seed if a.init_seed is not None else a.seed, sched=a.sched, lam_r=a.lam_r, pair=c,   # [修改 2026-11-30] 加 3 列
         subgroup=sub.get(c, '?'), model=a.variant, **pair_metrics(v, c, gidx, cs=cscale)) for c, v in preds.items() if 'ctrl' not in c]
df = pd.DataFrame(rows); df.to_csv(f'{OUT}/{tag}_test.csv', index=False)   # [修改 2026-11-29] 这一行和上面 savez 都改为写到 OUT
print(df.groupby('subgroup')[['mse_de20', 'mse_nonadd20', 'dpearson_de20', 'dpearson_all']].mean().round(4), flush=True)
print('DONE', tag, flush=True)
