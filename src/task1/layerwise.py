"""Block-by-block engine over the calibration sequences. It gathers per-projection input statistics,
calls a compress function on each block, and logs local, cumulative and per-projection errors."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..common import free_mem
from .arch import PROJ, SHORT, KEY_MOD


class _Stop(Exception):
    pass


@torch.no_grad()
def capture_layer_kwargs(ws, ids):
    """Run the model until block 0 and keep the keyword arguments it receives (rotary embeddings,
    attention mask, positions) so blocks can be called on their own."""
    store = {}
    def hook(mod, args, kwargs):
        store['kw'] = dict(kwargs); raise _Stop
    h = ws.layers[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        ws.model(input_ids=ids.to(ws.dev), use_cache=False)
    except _Stop:
        pass
    finally:
        h.remove()
    kw = store['kw']; kw.pop('hidden_states', None)
    return kw


def _o(x):
    return x[0] if isinstance(x, (tuple, list)) else x


@torch.no_grad()
def run_layer(ws, layer, x, kw):
    bs = ws.cfg['calib_bs']
    return torch.cat([_o(layer(x[i:i + bs], **kw)) for i in range(0, x.shape[0], bs)])


@torch.no_grad()
def run_layer_collect(ws, layer, x, kw, want_gram):
    """Dense forward of a block that accumulates, per distinct projection input: sum x^2, sum |x|, token
    count and optionally the FP32 Gram matrix X^T X."""
    st, hooks = {}, []
    for key, mname in KEY_MOD.items():
        mod = layer.get_submodule(mname); d = mod.in_features
        st[key] = dict(sq=torch.zeros(d, device=ws.dev), ab=torch.zeros(d, device=ws.dev), n=0,
                       gram=torch.zeros(d, d, device=ws.dev) if want_gram else None)
        def hook(m, inp, out, key=key):
            z = inp[0].reshape(-1, inp[0].shape[-1]).float(); s = st[key]
            s['sq'] += (z * z).sum(0); s['ab'] += z.abs().sum(0); s['n'] += z.shape[0]
            if s['gram'] is not None:
                s['gram'].addmm_(z.t(), z)
        hooks.append(mod.register_forward_hook(hook))
    try:
        out = run_layer(ws, layer, x, kw)
    finally:
        for h in hooks: h.remove()
    return st, out


@torch.no_grad()
def run_layer_err(ws, layer, x, kw, ref_w):
    """Forward of the compressed block; per projection ||y - W_ref x||^2 / ||W_ref x||^2 on its inputs."""
    acc, hooks = {p: torch.zeros(2, device=ws.dev, dtype=torch.float64) for p in PROJ}, []
    for p in PROJ:
        mod = layer.get_submodule(p)
        def hook(m, inp, out, p=p):
            y_ref = F.linear(inp[0], ref_w[p], m.bias).float()
            acc[p][0] += (out.float() - y_ref).pow(2).sum(); acc[p][1] += y_ref.pow(2).sum()
        hooks.append(mod.register_forward_hook(hook))
    try:
        out = run_layer(ws, layer, x, kw)
    finally:
        for h in hooks: h.remove()
    return out, {SHORT[p]: float(acc[p][0] / acc[p][1].clamp(min=1e-30)) for p in PROJ}


def sqdist(a, b, chunk=4):
    num = den = 0.0
    for i in range(0, a.shape[0], chunk):
        x, y = a[i:i + chunk].float(), b[i:i + chunk].float()
        num += (x - y).pow(2).sum().item(); den += y.pow(2).sum().item()
    return num, den


def relerr(a, b):
    n, d = sqdist(a, b)
    return n / max(d, 1e-30)


@torch.no_grad()
def layerwise(ws, compress_fn, stat_source='comp', want_gram=False, track=True):
    """Process blocks in order.
    stat_source='comp': statistics from inputs produced by the already-compressed earlier blocks
                        (sequential, as in the Wanda reference code);
    stat_source='dense': statistics from the unchanged model's activations (as in the AWQ reference).
    compress_fn(li, layer, ctx) -> (info, ref_weights); ref_weights=None means the block was left unchanged.
    Logged per block: local error of the compressed vs dense block on the same input, relative to the
    block output (local_relerr) and to the dense residual update (local_relerr_update); cumulative error of
    the compressed path vs the dense model's hidden state (cum_relerr); per-projection errors."""
    bs = ws.cfg['calib_bs']; calib = ws.calib
    kw = capture_layer_kwargs(ws, calib[:bs])
    emb = ws.model.model.embed_tokens
    x_c = torch.cat([emb(calib[i:i + bs].to(ws.dev)) for i in range(0, len(calib), bs)])
    x_d = x_c.clone() if (track or stat_source == 'dense') else None
    log = dict(stat_source=stat_source, n_calib_seqs=int(calib.shape[0]), layers=[])
    for li, layer in enumerate(ws.layers):
        src = x_d if stat_source == 'dense' else x_c
        stats, out_src = run_layer_collect(ws, layer, src, kw, want_gram)
        if stat_source == 'dense':
            out_d = out_src
            ref_local = run_layer(ws, layer, x_c, kw) if track else None
        else:
            ref_local = out_src
            out_d = run_layer(ws, layer, x_d, kw) if track else None
        ctx = dict(stats=stats, kw=kw, x0=src[:bs], y0=out_src[:bs])
        info, ref_w = compress_fn(li, layer, ctx)
        del stats, ctx
        entry = dict(layer=li, **info)
        if ref_w is None:
            x_c = ref_local
        else:
            out_c, perr = run_layer_err(ws, layer, x_c, kw, ref_w)
            num, den = sqdist(out_c, ref_local)
            dnum, _ = sqdist(ref_local, x_c)
            entry.update(local_relerr=num / max(den, 1e-30), local_relerr_update=num / max(dnum, 1e-30),
                         cum_relerr=relerr(out_c, out_d), proj_relerr=perr)
            x_c = out_c
            del ref_w
        if x_d is not None:
            x_d = out_d
        log['layers'].append(entry)
        del out_src, ref_local
        free_mem(ws.dev)
    del x_c, x_d
    free_mem(ws.dev)
    return log
