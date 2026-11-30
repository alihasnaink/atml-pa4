"""Part A attention operators on [B, H, L, d] tensors.

dense_attention     explicit scores, causal mask, stable softmax, P V (materialises L x L per head).
tiled_attention     online-softmax over key tiles, query tiles, causal tile skipping; plain autograd, so the
                    backward stores every tile's intermediates (a known limitation, reported).
TiledAttention      the same forward under no_grad, saving only O and the row log-sum-exp; a hand-written tiled
                    backward recomputes P tile by tile (FlashAttention-style recomputation, in Python).
sdpa                torch.nn.functional.scaled_dot_product_attention, optionally forced to one backend.

Conventions: matmul inputs stay in the input dtype; scores, softmax statistics and accumulators are FP32;
outputs are cast back to the input dtype. Rows with no admissible key return 0 (dense/tiled)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _causal(Lq, Lk, dev, q0=0, k0=0):
    qi = torch.arange(q0, q0 + Lq, device=dev)[:, None]
    kj = torch.arange(k0, k0 + Lk, device=dev)[None, :]
    return kj <= qi


def dense_attention(q, k, v, causal=True, key_mask=None):
    """key_mask: optional bool [B, L] (True = key may be attended), combined with the causal mask."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    s = torch.matmul(q, k.transpose(-1, -2)).float() * scale
    allow = None
    if causal:
        allow = _causal(q.shape[-2], k.shape[-2], q.device)
    if key_mask is not None:
        km = key_mask[:, None, None, :]
        allow = km if allow is None else (allow & km)
    if allow is not None:
        s = s.masked_fill(~allow, float('-inf'))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.exp(s - m)
    l = p.sum(-1, keepdim=True)
    o = torch.matmul(p.to(v.dtype), v).float() if v.dtype != torch.float32 else torch.matmul(p, v)
    o = torch.where(l > 0, o / l.clamp_min(1e-30), torch.zeros_like(o))
    return o.to(q.dtype)


def tiled_attention(q, k, v, tile=128, causal=True, key_mask=None):
    """Exact blockwise forward with an online softmax; never forms an L x L tensor."""
    B, H, L, d = q.shape
    scale = 1.0 / math.sqrt(d)
    outs = []
    for q0 in range(0, L, tile):
        qi = q[:, :, q0:q0 + tile]; lq = qi.shape[-2]
        m = torch.full((B, H, lq, 1), float('-inf'), device=q.device)
        l = torch.zeros((B, H, lq, 1), device=q.device)
        o = torch.zeros((B, H, lq, d), device=q.device)
        k_end = min(L, q0 + lq) if causal else L
        for k0 in range(0, k_end, tile):
            kj, vj = k[:, :, k0:k0 + tile], v[:, :, k0:k0 + tile]
            s = torch.matmul(qi, kj.transpose(-1, -2)).float() * scale
            allow = None
            if causal and k0 + kj.shape[-2] - 1 > q0:                    # tile crosses the diagonal
                allow = _causal(lq, kj.shape[-2], q.device, q0, k0)
            if key_mask is not None:
                km = key_mask[:, None, None, k0:k0 + kj.shape[-2]]
                allow = km if allow is None else (allow & km)
            if allow is not None:
                s = s.masked_fill(~allow, float('-inf'))
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)                                # 0 when m = -inf
            p = torch.exp(s - m_safe)
            l = alpha * l + p.sum(-1, keepdim=True)
            pv = torch.matmul(p.to(v.dtype), vj).float() if v.dtype != torch.float32 else torch.matmul(p, vj)
            o = alpha * o + pv
            m = m_new
        outs.append(torch.where(l > 0, o / l.clamp_min(1e-30), torch.zeros_like(o)))
    return torch.cat(outs, dim=2).to(q.dtype)


class TiledAttention(torch.autograd.Function):
    """Causal tiled attention with a recomputation backward. Saves q, k, v, O and LSE only."""

    @staticmethod
    def forward(ctx, q, k, v, tile):
        B, H, L, d = q.shape
        scale = 1.0 / math.sqrt(d)
        O = torch.empty((B, H, L, d), device=q.device, dtype=torch.float32)
        LSE = torch.empty((B, H, L, 1), device=q.device, dtype=torch.float32)
        for q0 in range(0, L, tile):
            qi = q[:, :, q0:q0 + tile]; lq = qi.shape[-2]
            m = torch.full((B, H, lq, 1), float('-inf'), device=q.device)
            l = torch.zeros((B, H, lq, 1), device=q.device)
            o = torch.zeros((B, H, lq, d), device=q.device)
            for k0 in range(0, min(L, q0 + lq), tile):
                kj, vj = k[:, :, k0:k0 + tile], v[:, :, k0:k0 + tile]
                s = torch.matmul(qi, kj.transpose(-1, -2)).float() * scale
                if k0 + kj.shape[-2] - 1 > q0:
                    s = s.masked_fill(~_causal(lq, kj.shape[-2], q.device, q0, k0), float('-inf'))
                m_new = torch.maximum(m, s.amax(-1, keepdim=True))
                alpha = torch.exp(m - m_new); p = torch.exp(s - m_new)
                l = alpha * l + p.sum(-1, keepdim=True)
                o = alpha * o + torch.matmul(p.to(v.dtype), vj).float()
                m = m_new
            O[:, :, q0:q0 + lq] = o / l
            LSE[:, :, q0:q0 + lq] = m + torch.log(l)
        ctx.save_for_backward(q, k, v, O, LSE)
        ctx.tile = tile
        return O.to(q.dtype)

    @staticmethod
    def backward(ctx, dO):
        q, k, v, O, LSE = ctx.saved_tensors
        tile = ctx.tile
        B, H, L, d = q.shape
        scale = 1.0 / math.sqrt(d)
        dOf = dO.float()
        Dsum = (dOf * O).sum(-1, keepdim=True)                          # rowsum(dO * O)
        dQ = torch.zeros((B, H, L, d), device=q.device, dtype=torch.float32)
        dK = torch.zeros_like(dQ); dV = torch.zeros_like(dQ)
        for k0 in range(0, L, tile):
            kj, vj = k[:, :, k0:k0 + tile], v[:, :, k0:k0 + tile]; lk = kj.shape[-2]
            dKj = torch.zeros((B, H, lk, d), device=q.device); dVj = torch.zeros_like(dKj)
            for q0 in range((k0 // tile) * tile, L, tile):
                qi = q[:, :, q0:q0 + tile]; lq = qi.shape[-2]
                s = torch.matmul(qi, kj.transpose(-1, -2)).float() * scale
                if k0 + lk - 1 > q0:
                    s = s.masked_fill(~_causal(lq, lk, q.device, q0, k0), float('-inf'))
                p = torch.exp(s - LSE[:, :, q0:q0 + lq])
                dOi = dOf[:, :, q0:q0 + lq]
                dVj += torch.matmul(p.transpose(-1, -2), dOi)
                dP = torch.matmul(dOi, vj.float().transpose(-1, -2))
                dS = p * (dP - Dsum[:, :, q0:q0 + lq])
                dQ[:, :, q0:q0 + lq] += torch.matmul(dS, kj.float()) * scale
                dKj += torch.matmul(dS.transpose(-1, -2), qi.float()) * scale
            dK[:, :, k0:k0 + lk] = dKj; dV[:, :, k0:k0 + lk] = dVj
        return dQ.to(q.dtype), dK.to(k.dtype), dV.to(v.dtype), None


def tiled_attention_recompute(q, k, v, tile=128):
    return TiledAttention.apply(q, k, v, tile)


SDPA_BACKENDS = ['FLASH_ATTENTION', 'EFFICIENT_ATTENTION', 'CUDNN_ATTENTION', 'MATH']


def sdpa(q, k, v, backend=None, causal=True, attn_mask=None):
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=causal and attn_mask is None)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel(getattr(SDPBackend, backend)):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=causal and attn_mask is None)


def dispatched_sdpa_backend(q, k, v):
    """Name of the aten SDPA kernel the default dispatcher actually ran (from the profiler)."""
    from torch.profiler import profile, ProfilerActivity
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if q.is_cuda else [])
    with profile(activities=acts) as prof:
        with torch.no_grad():
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
    names = {e.key for e in prof.key_averages()}
    for tag, op in [('FLASH_ATTENTION', 'flash'), ('EFFICIENT_ATTENTION', 'efficient'),
                    ('CUDNN_ATTENTION', 'cudnn'), ('MATH', 'math')]:
        if any('scaled_dot_product' in n and op in n for n in names):
            return tag
    return 'unknown: ' + ', '.join(sorted(n for n in names if 'attention' in n.lower()))
