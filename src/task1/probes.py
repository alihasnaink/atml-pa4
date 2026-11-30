"""Sensitivity probes on the unchanged model, using calibration data only."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from ..common import jdump, reset_peak, peak_mib
from .arch import PROJ, GROUPS, IN_KEY, K, get_w
from .awq import awq_search, quantize_layer, make_quant_fn
from .evaluation import calib_nll
from .layerwise import layerwise
from .pruning import row_ranks, per_row_k


def sensitivity_probe(ws):
    """One pass over the dense model collecting, per projection:
    (a) pruning error curves e_p(s) = ||(W - W_s) X||^2 / ||W X||^2 for the Wanda and magnitude masks on the
        s grid, exact over all calibration tokens via the Gram matrix;
    (b) the OWL layer outlier ratio of Wanda scores (share > M * layer mean);
    (c) AWQ search at uniform b in q3_bit_choices: chosen scales and relative output error;
    (d) input-channel RMS and score deciles (score distributions)."""
    cfg = ws.cfg; grid = cfg['s_grid']; bit_choices = cfg['q3_bit_choices']
    probe = dict(curves={'magnitude': {}, 'wanda': {}}, owl_lod=[], awq_err={b: {} for b in bit_choices},
                 awq_alpha={b: {} for b in bit_choices}, score_deciles={})
    rms, scales = {}, {b: {} for b in bit_choices}

    def fn(li, layer, ctx):
        st = ctx['stats']
        for gk in st:
            rms[f'{li}.{gk}'] = (st[gk]['sq'] / st[gk]['n']).sqrt().cpu().numpy()
        tot, cnt, wanda_S = 0.0, 0, []
        for p in PROJ:
            k = K(li, p); W = get_w(layer, p).float(); G = st[IN_KEY[p]]['gram']; n = W.numel()
            den = ((W @ G) * W).sum().item()
            norms = st[IN_KEY[p]]['sq'].sqrt()
            for sname in ['magnitude', 'wanda']:
                S = W.abs() if sname == 'magnitude' else W.abs() * norms[None]
                R = row_ranks(S); curve = []
                for s in grid:
                    dW = W * (R < per_row_k(round(s * n), W.shape[0], ws.dev)[:, None])
                    curve.append(((dW @ G) * dW).sum().item() / den)
                    del dW
                probe['curves'][sname][k] = curve
                qs = torch.linspace(0, 1, 11, device=ws.dev)
                probe['score_deciles'][f'{k}.{sname}'] = torch.quantile(
                    S.flatten()[:: max(1, n // (1 << 23))], qs).tolist()
                if sname == 'wanda':
                    tot += S.sum().item(); cnt += n; wanda_S.append(S)
                del R
        mean = tot / cnt
        probe['owl_lod'].append(sum(int((S > cfg['owl_M'] * mean).sum()) for S in wanda_S) / cnt)
        del wanda_S
        for b in bit_choices:
            for gk, ps in GROUPS:
                r = awq_search([get_w(layer, p).float() for p in ps], [b] * len(ps), st[gk]['gram'],
                               st[gk]['ab'] / st[gk]['n'], cfg['awq_grid'], ws.gs)
                scales[b][f'{li}.{gk}'] = r['s'].cpu()
                probe['awq_alpha'][b][f'{li}.{gk}'] = r['alpha']
                for p, e in zip(ps, r['rel_err']):
                    probe['awq_err'][b][K(li, p)] = e
        print(f'  probe block {li}: OWL outlier ratio {probe["owl_lod"][-1]:.4f}', flush=True)
        return {}, None

    t0 = time.time(); ws.restore(); reset_peak(ws.dev)
    layerwise(ws, fn, stat_source='comp', want_gram=True, track=False)
    probe['time_s'] = time.time() - t0; probe['peak_alloc_MiB'] = peak_mib(ws.dev)
    jdump(probe, ws.out / 'probe' / 'sensitivity_probe.json')
    np.savez_compressed(ws.out / 'probe' / 'activation_rms.npz', **rms)
    torch.save(scales, ws.out / 'probe' / 'awq_scales_probe.pt')
    return probe, scales


def e2e_block_probe(ws, scales):
    """Quantize ONE block with the AWQ-style quantizer at b (scales from the probe), measure the increase of
    mean NLL over all calibration sequences, restore the block. Repeated for every block and b."""
    t0 = time.time(); ws.restore()
    base = calib_nll(ws)
    delta = {b: [] for b in ws.cfg['q3_bit_choices']}
    for li in range(ws.L):
        for b in ws.cfg['q3_bit_choices']:
            sc = {gk: scales[b][f'{li}.{gk}'] for gk, _ in GROUPS}
            quantize_layer(ws, li, ws.layers[li], {K(li, p): b for p in PROJ}, awq=True, scales=sc)
            delta[b].append(calib_nll(ws) - base)
            ws.restore_block(li)
        print(f'  e2e block {li}: ' + ' '.join(f'INT{b} {delta[b][-1]:+.4f}' for b in delta), flush=True)
    ws.restore()
    res = dict(base_calib_nll=base, delta_nll=delta, time_s=time.time() - t0)
    jdump(res, ws.out / 'probe' / 'e2e_block_probe.json')
    return res


@torch.no_grad()
def awq_rescaling_check(ws, bits=4):
    """Fold the AWQ scales found at `bits` WITHOUT rounding and compare logits with the unchanged model."""
    ws.restore()
    ids = ws.calib[:ws.cfg['fold_check_seqs']].to(ws.dev)
    base = ws.model(input_ids=ids, use_cache=False).logits.float()
    log = layerwise(ws, make_quant_fn(ws, {k: bits for k in ws.keys}, awq=True, do_quant=False),
                    stat_source='dense', want_gram=True)
    new = ws.model(input_ids=ids, use_cache=False).logits.float()
    kl = F.kl_div(new.log_softmax(-1), base.log_softmax(-1), log_target=True, reduction='none').sum(-1)
    res = dict(bits=bits, n_seqs=int(ids.shape[0]),
               max_abs_logit_diff=float((new - base).abs().max()),
               rel_logit_err=float((new - base).norm() / base.norm()),
               mean_kl=float(kl.mean()), max_kl=float(kl.max()),
               argmax_agreement=float((new.argmax(-1) == base.argmax(-1)).float().mean()),
               per_layer_fold_relerr=[e.get('fold_check_relerr') for e in log['layers']],
               per_layer_cum_relerr=[e['cum_relerr'] for e in log['layers']])
    del base, new, kl
    ws.restore()
    jdump(res, ws.out / 'probe' / 'awq_rescaling_check.json')
    return res
