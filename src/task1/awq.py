"""AWQ-style activation-aware scaling with the shared group quantizer, and the layer quantization
routine used by Q1 (no scaling), Q2 and Q3."""
from __future__ import annotations

import torch

from .arch import PROJ, SHORT, GROUPS, K, get_w
from .layerwise import run_layer, relerr
from .quant import quant_groupwise, pack_verify


def awq_search(Ws, bits_list, G, xmean, grid, gs=128):
    """Grid search over alpha for s = mean|x|^alpha / sqrt(max(s) * min(s)), as in AWQ. The objective is the
    summed squared output error of the group's projections over all calibration tokens, computed exactly
    from the Gram matrix G = X^T X: ||(Q(W diag s) diag(1/s) - W) X||_F^2 = tr(dW G dW^T).
    alpha = 0 gives s = 1, i.e. plain round-to-nearest."""
    den = [((W @ G) * W).sum().item() for W in Ws]
    best = None
    for a in grid:
        s = xmean.pow(a).clamp(min=1e-4)
        s = s / (s.max() * s.min()).sqrt()
        errs = []
        for W, b in zip(Ws, bits_list):
            dW = quant_groupwise(W * s[None], b, gs)[0] / s[None] - W
            errs.append(((dW @ G) * dW).sum().item())
            del dW
        if best is None or sum(errs) < best[0]:
            best = (sum(errs), a, s, errs)
    tot, a, s, errs = best
    return dict(alpha=a, s=s, rel_err=[e / max(d, 1e-30) for e, d in zip(errs, den)],
                group_rel_err=tot / max(sum(den), 1e-30))


@torch.no_grad()
def fold_scales(layer, S):
    """Fold the full-precision rescaling into the preceding operator where it is algebraically exact:
    input_layernorm -> q,k,v; post_attention_layernorm -> gate,up; up_proj output rows -> down_proj.
    o_proj's scale is not folded (v_proj has fewer output channels than o_proj has inputs under GQA); it is
    kept as an explicit FP16 vector, applied in quantize_layer and counted in the storage."""
    def mul_cols(p, s):
        w = get_w(layer, p); w.data.copy_((w.data.float() * s[None]).to(w.dtype))
    ln = layer.input_layernorm.weight
    ln.data.copy_((ln.data.float() / S['attn_in']).to(ln.dtype))
    for p in PROJ[0:3]: mul_cols(p, S['attn_in'])
    ln = layer.post_attention_layernorm.weight
    ln.data.copy_((ln.data.float() / S['mlp_in']).to(ln.dtype))
    for p in PROJ[4:6]: mul_cols(p, S['mlp_in'])
    up = get_w(layer, 'mlp.up_proj')
    up.data.copy_((up.data.float() / S['down_in'][:, None]).to(up.dtype))
    mul_cols('mlp.down_proj', S['down_in'])


@torch.no_grad()
def quantize_layer(ws, li, layer, bits, awq, ctx=None, scales=None, do_quant=True):
    """Quantize the 7 projections of block `li`. bits: {key: b}. With awq=True the scales are searched from
    ctx['stats'] (or taken from `scales`), folded, checked before rounding when ctx is given, then the
    weights are quantized, packed and replaced by their FP16 dequantized values."""
    info = dict(proj={}, awq={})
    S = {}
    if awq:
        for gk, ps in GROUPS:
            if scales is not None:
                S[gk] = scales[gk].to(ws.dev).float()
            else:
                st = ctx['stats'][gk]
                r = awq_search([get_w(layer, p).float() for p in ps], [bits[K(li, p)] for p in ps],
                               st['gram'], st['ab'] / st['n'], ws.cfg['awq_grid'], ws.gs)
                S[gk] = r['s']
                info['awq'][gk] = dict(alpha=r['alpha'], group_rel_err=r['group_rel_err'],
                                       rel_err={SHORT[p]: e for p, e in zip(ps, r['rel_err'])},
                                       s_max=float(r['s'].max()), s_min=float(r['s'].min()))
        fold_scales(layer, S)
        if ctx is not None:
            info['fold_check_relerr'] = relerr(run_layer(ws, layer, ctx['x0'], ctx['kw']), ctx['y0'])
    ref = {p: get_w(layer, p).detach().clone() for p in PROJ}
    if do_quant:
        for p in PROJ:
            W = get_w(layer, p).data.float(); b = bits[K(li, p)]
            so = S.get('o_in') if (awq and p == 'self_attn.o_proj') else None
            deq, q, sc, zp = quant_groupwise(W * so[None] if so is not None else W, b, ws.gs)
            if so is not None:
                deq = deq / so[None]
            nb = pack_verify(q, b, sc, zp)
            if so is not None:
                nb['awq_scale_bytes'] = int(so.numel() * 2)
            get_w(layer, p).data.copy_(deq.to(ws.dtype))
            info['proj'][SHORT[p]] = dict(bits=b, **nb)
            del W, deq, q
    return info, ref, S


def make_quant_fn(ws, bits, awq, do_quant=True):
    def fn(li, layer, ctx):
        info, ref, _ = quantize_layer(ws, li, layer, bits, awq, ctx=ctx, do_quant=do_quant)
        return info, ref
    return fn
