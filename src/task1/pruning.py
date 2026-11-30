"""Unstructured per-output-row and 2:4 masks, and the magnitude / Wanda compress functions."""
from __future__ import annotations

import torch

from .arch import PROJ, SHORT, IN_KEY, K, get_w


def row_ranks(S):
    idx = torch.argsort(S, dim=1, stable=True)
    r = torch.empty_like(idx)
    r.scatter_(1, idx, torch.arange(S.shape[1], device=S.device).expand_as(idx).contiguous())
    return r


def per_row_k(count, d_out, device):
    base, extra = divmod(int(count), d_out)
    k = torch.full((d_out,), base, device=device, dtype=torch.long)
    k[:extra] += 1
    return k


def rowwise_mask(S, count):
    """True = prune. Every output row removes its lowest-score weights. If `count` is not divisible by the
    number of rows, the first (count mod rows) rows remove one more, so the matrix total is exact."""
    return row_ranks(S) < per_row_k(count, S.shape[0], S.device)[:, None]


def nm_mask(S, n=2, m=4):
    """True = prune the (m - n) lowest scores in each group of m consecutive input channels."""
    d_out, d_in = S.shape
    idx = torch.argsort(S.view(d_out, d_in // m, m), dim=-1, stable=True)
    mask = torch.zeros((d_out, d_in // m, m), dtype=torch.bool, device=S.device)
    mask.scatter_(2, idx[..., : m - n], True)
    return mask.view(d_out, d_in)


def make_prune_fn(score, counts=None, record_overlap=False):
    """Compress function for the layer-wise engine.
    score: 'magnitude' (|W_ij|), 'wanda' (|W_ij| * ||X_j||_2), 'wanda24' (Wanda score with a 2:4 pattern).
    counts: {key: weights to remove} for the unstructured scores."""
    def fn(li, layer, ctx):
        st = ctx['stats']
        ref = {p: get_w(layer, p).detach().clone() for p in PROJ}
        info = dict(proj={})
        for p in PROJ:
            W = get_w(layer, p).data; k = K(li, p)
            mag = W.abs().float()
            S = mag if score == 'magnitude' else mag * st[IN_KEY[p]]['sq'].sqrt()[None, :]
            mask = nm_mask(S) if score == 'wanda24' else rowwise_mask(S, counts[k])
            d = dict(pruned=int(mask.sum()), n=int(W.numel()))
            if record_overlap and score != 'magnitude':
                mm = nm_mask(mag) if score == 'wanda24' else rowwise_mask(mag, counts[k])
                inter = int((mask & mm).sum())
                d.update(overlap_with_magnitude=inter / max(d['pruned'], 1),
                         jaccard_with_magnitude=inter / max(int((mask | mm).sum()), 1))
                norms = st[IN_KEY[p]]['sq'].sqrt()
                d['input_norm_max_over_median'] = float(norms.max() / norms.median().clamp(min=1e-12))
                qs = torch.linspace(0, 1, 11, device=S.device)
                d['wanda_score_deciles'] = torch.quantile(S.flatten()[:: max(1, S.numel() // (1 << 23))], qs).tolist()
                del mm
            W.masked_fill_(mask, 0)
            info['proj'][SHORT[p]] = d
            del S, mask, mag
        return info, ref
    return fn
