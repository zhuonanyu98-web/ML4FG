"""GEARS variants: A (Set-Transformer aggregation of perturbed-gene embeddings), B (additive residual)."""
import numpy as np, torch, torch.nn as nn
from gears.model import GEARS_Model, MLP


class SetAgg(nn.Module):
    """SAB (self-attention block) followed by PMA (pooling by multihead attention, 1 seed); order-invariant."""
    def __init__(self, h, heads=4):
        super().__init__()
        self.sab_att = nn.MultiheadAttention(h, heads, batch_first=True)
        self.sab_ln1, self.sab_ln2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.sab_ff = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
        self.seed = nn.Parameter(torch.randn(1, 1, h) * 0.02)
        self.pma_att = nn.MultiheadAttention(h, heads, batch_first=True)
        self.pma_ln1, self.pma_ln2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.pma_ff = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
        self.last_w = None

    def forward(self, E, pad):  # E [n,2,h], pad [n,2] True = padding
        z, _ = self.sab_att(E, E, E, key_padding_mask=pad, need_weights=False)
        z = self.sab_ln1(E + z); z = self.sab_ln2(z + self.sab_ff(z))
        q = self.seed.expand(E.shape[0], -1, -1)
        o, w = self.pma_att(q, z, z, key_padding_mask=pad, need_weights=True)
        self.last_w = w.squeeze(1).detach()  # [n,2] attention of the pooling step per perturbed gene
        o = self.pma_ln1(q + o); o = self.pma_ln2(o + self.pma_ff(o))
        return o.squeeze(1)


class VariantModel(GEARS_Model):
    def __init__(self, args):
        super().__init__(args)
        self.use_attn, self.use_resid = args.get('attn', False), args.get('resid', False)
        H = args['hidden_size']
        if self.use_attn:
            self.set_agg = SetAgg(H)
        if self.use_resid:
            self.register_buffer('delta_table', args['delta_table'].float())   # [num_perts, num_genes]
            self.register_buffer('delta_avail', args['delta_avail'].bool())    # [num_perts]
        self.last_r = None

    def _effect(self, n, perts):
        """Predicted perturbation effect (model output minus control-cell expression) for n cells with
        perturbation index lists `perts` (-1 = none). Does not depend on x."""
        dev = self.args['device']; G = self.num_genes
        ar = torch.arange(G, device=dev).repeat(n)
        emb = self.bn_emb(self.gene_emb(ar)); base_emb = self.emb_trans(emb)
        pos_emb = self.emb_pos(ar)
        for i, layer in enumerate(self.layers_emb_pos):
            pos_emb = layer(pos_emb, self.G_coexpress, self.G_coexpress_weight)
            if i < len(self.layers_emb_pos) - 1: pos_emb = pos_emb.relu()
        base_emb = self.emb_trans_v2(base_emb + 0.2 * pos_emb).reshape(n, G, -1)

        pg = self.pert_emb(torch.arange(self.num_perts, device=dev))
        for i, layer in enumerate(self.sim_layers):
            pg = layer(pg, self.G_sim, self.G_sim_weight)
            if i < self.num_layers - 1: pg = pg.relu()

        cells = [i for i, l in enumerate(perts) if any(j != -1 for j in l)]
        if cells:
            idx = torch.full((len(cells), 2), -1, dtype=torch.long)
            for r, i in enumerate(cells):
                v = [j for j in perts[i] if j != -1][:2]
                idx[r, :len(v)] = torch.tensor(v)
            idx = idx.to(dev); pad = idx < 0
            E = pg[idx.clamp(min=0)] * (~pad).unsqueeze(-1)
            if self.use_attn:
                pooled = self.set_agg(E, pad)
            else:
                pooled = E.sum(1)
            if pooled.shape[0] == 1: pooled = pooled.repeat(2, 1); fused = self.pert_fuse(pooled)[:1]
            else: fused = self.pert_fuse(pooled)
            base_emb = base_emb.clone()
            base_emb[torch.tensor(cells, device=dev)] = base_emb[torch.tensor(cells, device=dev)] + fused.unsqueeze(1)

        base_emb = self.transform(self.bn_pert_base(base_emb.reshape(n * G, -1)))
        out = self.recovery_w(base_emb).reshape(n, G, -1).unsqueeze(-1) * self.indv_w1
        out = torch.sum(out, axis=2) + self.indv_b1
        cg = self.cross_gene_state(out.reshape(n, G, -1).squeeze(2)).repeat(1, G).reshape(n, G, -1)
        out = torch.sum(torch.cat([out, cg], 2) * self.indv_w2, axis=2) + self.indv_b2
        return out  # [n, G]

    def forward(self, data):
        x, pert_idx = data.x, data.pert_idx
        n = len(data.batch.unique()); G = self.num_genes
        perts = [list(map(int, p)) for p in pert_idx]
        eff = self._effect(n, perts)
        self.last_r = None
        if self.use_resid:
            dbl = [i for i, l in enumerate(perts) if sum(j != -1 for j in l) == 2]
            if dbl:
                genes = sorted({j for i in dbl for j in perts[i]})
                miss = [g for g in genes if not bool(self.delta_avail[g])]
                pred_single = {}
                if miss:  # GEARS-predicted single-gene shift for genes unseen as singles in training
                    e = self._effect(len(miss), [[g] for g in miss])
                    pred_single = {g: e[k] for k, g in enumerate(miss)}
                add = torch.stack([sum(self.delta_table[g] if g not in pred_single else pred_single[g]
                                       for g in perts[i]) for i in dbl])
                di = torch.tensor(dbl, device=eff.device)
                r = eff[di]; self.last_r = r
                eff = eff.clone(); eff[di] = add + r
        return (eff.reshape(n * G, 1) + x.reshape(-1, 1)).reshape(n, G)
