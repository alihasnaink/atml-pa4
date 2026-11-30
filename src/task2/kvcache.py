"""Part C engine: prefill, question-aware importance scores, the five compressed caches at one byte budget,
teacher-forced scoring and greedy decoding on an edited Hugging Face DynamicCache.

Cache editing rules
- Cached keys are post-RoPE, so a retained key keeps its original absolute rotary position.
- New tokens get position_ids = their original absolute positions (context length + offset) and
  cache_position = physical cache length + offset, so the causal mask and appends stay consistent.
- Retention is selected independently per (layer, KV head) for the question-aware rule and the hybrid
  (every head keeps the same count, so tensors stay rectangular); sink+recent is one shared position list.

Methods (all at the case-specific budget = actual bytes of the uniform INT4 channel-wise-K/token-wise-V cache
of the pre-question context):
  fp16          unchanged reference
  sink_recent   FP16 eviction: 8 sinks + most recent positions
  question      FP16 eviction: 8 sinks + 64 recent + top question-aware positions (SnapKV-inspired, simplified)
  int4_token    INT4, token-wise K and V
  int4_kivi     INT4, channel-wise K / token-wise V (the budget reference)
  hybrid        FP16 sinks + recent + top question-aware positions; the rest INT2 channel-wise K / token-wise V"""
from __future__ import annotations

import math, re, time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from ..common import sync, reset_peak
from .kvquant import (G, PackedBlock, fake_quant, bytes_fp16, bytes_quant, bytes_evict, bytes_hybrid,
                      max_evict_positions, min_hybrid_groups)

METHODS = ['fp16', 'sink_recent', 'question', 'int4_token', 'int4_kivi', 'hybrid']
COMPRESSED = METHODS[1:]
QUANT_LAYOUT = {'int4_token': ('token', 'token'), 'int4_kivi': ('channel', 'token')}
CODE_RE = re.compile(r'(?<!\d)(\d{5})(?!\d)')


def model_consts(model):
    c = model.config
    return dict(n_layers=c.num_hidden_layers, n_kv_heads=c.num_key_value_heads, n_heads=c.num_attention_heads,
                head_dim=getattr(c, 'head_dim', None) or c.hidden_size // c.num_attention_heads)


def layer_kv(cache, l):
    if hasattr(cache, 'layers'):
        return cache.layers[l].keys, cache.layers[l].values
    return cache.key_cache[l], cache.value_cache[l]


def set_layer_kv(cache, l, k, v):
    if hasattr(cache, 'layers'):
        cache.layers[l].keys, cache.layers[l].values = k, v
    else:
        cache.key_cache[l], cache.value_cache[l] = k, v


def cache_len(cache):
    return layer_kv(cache, 0)[0].shape[-2]


def make_cache(kv):
    return DynamicCache(ddp_cache_data=[(k, v) for k, v in kv])


def extract_code(text):
    m = CODE_RE.search(text)
    return m.group(1) if m else None


@torch.no_grad()
def prefill(model, ids, dev):
    out = model(input_ids=torch.as_tensor([ids], device=dev), use_cache=True, logits_to_keep=1)
    return out.past_key_values


@torch.no_grad()
def forward(model, cache, ids, pos0, phys0, dev, all_logits=False):
    n = len(ids)
    out = model(input_ids=torch.as_tensor([ids], device=dev), past_key_values=cache, use_cache=True,
                position_ids=torch.arange(pos0, pos0 + n, device=dev)[None],
                cache_position=torch.arange(phys0, phys0 + n, device=dev),
                logits_to_keep=0 if all_logits else 1)
    return out.logits[0].float()


@torch.no_grad()
def question_scores(model, cache, suffix, Lc, dev, pool_kernel):
    """Run the question suffix over the full FP16 cache, recompute each layer's post-RoPE query projections
    from the attention input, and score context positions by masked FP32 softmax attention from the suffix
    queries, summed over suffix queries and over the query heads of each KV group, then max-pooled.
    The suffix entries are cropped away afterwards. Returns [n_layers, Hkv, Lc] (CPU, float32)."""
    mc = model_consts(model); grp = mc['n_heads'] // mc['n_kv_heads']; S = len(suffix)
    qs, hooks = {}, []

    def hook(mod, args, kwargs):
        h = kwargs.get('hidden_states', args[0] if args else None)
        cos, sin = kwargs['position_embeddings']
        q = mod.q_proj(h).view(h.shape[0], h.shape[1], -1, mc['head_dim']).transpose(1, 2)
        qs[mod.layer_idx] = apply_rotary_pos_emb(q, q, cos, sin)[0].float()
    for layer in model.model.layers:
        hooks.append(layer.self_attn.register_forward_pre_hook(hook, with_kwargs=True))
    try:
        forward(model, cache, suffix, Lc, Lc, dev)
    finally:
        for h in hooks:
            h.remove()
    allow = torch.ones(S, Lc + S, dtype=torch.bool, device=dev)
    allow[:, Lc:] = torch.ones(S, S, dtype=torch.bool, device=dev).tril()
    out = []
    for l in range(mc['n_layers']):
        k = layer_kv(cache, l)[0][0].float()                            # [Hkv, Lc+S, dh]
        k = k.repeat_interleave(grp, dim=0)                             # [H, Lc+S, dh]
        s = torch.matmul(qs[l][0], k.transpose(-1, -2)) / math.sqrt(mc['head_dim'])
        p = torch.softmax(s.masked_fill(~allow, float('-inf')), dim=-1)[:, :, :Lc].sum(1)   # [H, Lc]
        p = p.view(mc['n_kv_heads'], grp, Lc).sum(1)
        if pool_kernel and pool_kernel > 1:
            p = F.max_pool1d(p[:, None], pool_kernel, stride=1, padding=pool_kernel // 2)[:, 0, :Lc]
        out.append(p.cpu())
    cache.crop(Lc)
    return torch.stack(out)


# ---- retention sets -----------------------------------------------------------------------------------------
def forced_positions(Lc, sinks, recent):
    return sorted(set(range(min(sinks, Lc))) | set(range(max(0, Lc - recent), Lc)))


def sink_recent_idx(Lc, m, sinks):
    return sorted(set(range(min(sinks, m))) | set(range(Lc - (m - min(sinks, m)), Lc)))


def topk_idx(scores, Lc, m, forced):
    """Per (layer, KV head): forced positions + the (m - |forced|) highest-scored others; sorted. [nl, Hkv, m]."""
    s = scores.clone()
    f = torch.tensor(forced, dtype=torch.long)
    s[:, :, f] = float('inf')
    return torch.sort(s.topk(m, dim=-1).indices, dim=-1).values


def complement(idx, Lc):
    nl, H, m = idx.shape
    mask = torch.ones(nl, H, Lc, dtype=torch.bool)
    mask.scatter_(2, idx, False)
    return torch.nonzero(mask.view(-1, Lc), as_tuple=False)[:, 1].view(nl, H, Lc - m)


# ---- building one compressed cache ---------------------------------------------------------------------------------
def build(method, base, Lc, scores, mc, cfg, dev):
    """base: list of (k, v) [1, Hkv, Lc, dh] FP16 on dev. Returns (cache tensors list, info dict)."""
    sinks, recent, ib = cfg['c_sinks'], cfg['c_recent'], cfg['c_index_bytes']
    budget = bytes_quant(mc, Lc, cfg['c_bits'])
    info = dict(method=method, Lc=Lc, budget_bytes=budget, fp16_bytes=bytes_fp16(mc, Lc))
    if method == 'fp16':
        info.update(realized_bytes=bytes_fp16(mc, Lc), phys=Lc, qlen=None)
        return [(k, v) for k, v in base], info
    if method in ('sink_recent', 'question'):
        shared = method == 'sink_recent'
        m = max_evict_positions(mc, Lc, budget, shared, ib, sinks + recent)
        if shared:
            idx = torch.tensor(sink_recent_idx(Lc, m, sinks))[None, None].expand(mc['n_layers'], mc['n_kv_heads'], m)
        else:
            idx = topk_idx(scores, Lc, m, forced_positions(Lc, sinks, recent))
        idx_store = (idx[0, 0] if shared else idx).to(torch.int16)       # what would be serialised
        out, nb = [], idx_store.numel() * idx_store.element_size()
        for l, (k, v) in enumerate(base):
            gi = idx[l].to(dev)[None, :, :, None].expand(1, -1, -1, k.shape[-1])
            kk, vv = k.gather(2, gi), v.gather(2, gi)
            nb += (kk.numel() + vv.numel()) * 2                         # stored as FP16
            out.append((kk, vv))
        assert nb == bytes_evict(mc, m, shared, ib), (nb, bytes_evict(mc, m, shared, ib))
        keep = torch.zeros(mc['n_layers'], mc['n_kv_heads'], Lc, dtype=torch.bool); keep.scatter_(2, idx.contiguous(), True)
        info.update(realized_bytes=nb, phys=m, qlen=None, kept_positions=m, keep_mask=keep,
                    index_bytes=idx_store.numel() * idx_store.element_size(), shared_indices=shared)
        return out, info
    if method in QUANT_LAYOUT:
        lk, lv = QUANT_LAYOUT[method]
        nq = (Lc // G) * G; out, nb = [], 0
        for k, v in base:
            pk, pv = PackedBlock(k[0, :, :nq], cfg['c_bits'], lk), PackedBlock(v[0, :, :nq], cfg['c_bits'], lv)
            rk, rv = k[:, :, nq:], v[:, :, nq:]
            nb += pk.nbytes() + pv.nbytes() + rk.numel() * 2 + rv.numel() * 2
            out.append((torch.cat([pk.dequantize(k.dtype)[None], rk], 2), torch.cat([pv.dequantize(v.dtype)[None], rv], 2)))
        assert nb == bytes_quant(mc, Lc, cfg['c_bits']), (nb, bytes_quant(mc, Lc, cfg['c_bits']))
        info.update(realized_bytes=nb, phys=Lc, qlen=nq, fp16_residual_tokens=Lc - nq)
        return out, info
    if method == 'hybrid':
        b = cfg['c_hybrid_bits']
        g = min_hybrid_groups(mc, Lc, budget, b, ib, sinks + recent)
        f = Lc - G * g
        hi = topk_idx(scores, Lc, f, forced_positions(Lc, sinks, recent))      # FP16 positions [nl, Hkv, f]
        lo = complement(hi, Lc)                                            # INT2 positions  [nl, Hkv, 64 g]
        hi16 = hi.to(torch.int16)
        out, nb = [], hi16.numel() * hi16.element_size()
        for l, (k, v) in enumerate(base):
            dh = k.shape[-1]
            gl = lo[l].to(dev)[None, :, :, None].expand(1, -1, -1, dh)
            gh = hi[l].to(dev)[None, :, :, None].expand(1, -1, -1, dh)
            kh, vh = k.gather(2, gh), v.gather(2, gh)
            nb += kh.numel() * 2 + vh.numel() * 2
            kk, vv = k.clone(), v.clone()
            if g > 0:
                pk = PackedBlock(k.gather(2, gl)[0], b, 'channel'); pv = PackedBlock(v.gather(2, gl)[0], b, 'token')
                nb += pk.nbytes() + pv.nbytes()
                kk.scatter_(2, gl, pk.dequantize(k.dtype)[None]); vv.scatter_(2, gl, pv.dequantize(v.dtype)[None])
            out.append((kk, vv))
        assert nb == bytes_hybrid(mc, Lc, g, b, ib), (nb, bytes_hybrid(mc, Lc, g, b, ib))
        keep = torch.zeros(mc['n_layers'], mc['n_kv_heads'], Lc, dtype=torch.bool); keep.scatter_(2, hi, True)
        info.update(realized_bytes=nb, phys=Lc, qlen=None, int2_groups_per_channel=g, fp16_positions=f,
                    fp16_selected_beyond_safeguards=f - len(forced_positions(Lc, sinks, recent)),
                    index_bytes=hi16.numel() * hi16.element_size(), keep_mask=keep)
        return out, info
    raise ValueError(method)


def quantize_tail(cache, info, method, cfg):
    """INT4 layouts: once the FP16 tail (residual context + suffix + generated tokens) holds a complete
    64-token block, quantize that block with the method's layout."""
    if method not in QUANT_LAYOUT or info['qlen'] is None:
        return 0
    lk, lv = QUANT_LAYOUT[method]; n = 0
    while cache_len(cache) - info['qlen'] >= G:
        a, b = info['qlen'], info['qlen'] + G
        for l in range(len(cache.layers) if hasattr(cache, 'layers') else len(cache.key_cache)):
            k, v = layer_kv(cache, l)
            k[:, :, a:b] = fake_quant(k[0, :, a:b], cfg['c_bits'], lk)[None]
            v[:, :, a:b] = fake_quant(v[0, :, a:b], cfg['c_bits'], lv)[None]
        info['qlen'] = b; n += 1
    return n


def log_softmax32(x):
    return torch.log_softmax(x.float(), dim=-1)


@torch.no_grad()
def evaluate_method(model, tok, method, kv, info, enc, cfg, dev, ref_lp=None, eos_ids=()):
    """Teacher-forced pass (answer NLL, logit KL from FP16) and greedy generation on one compressed cache."""
    Lc, S = enc['n_context'], enc['n_suffix']
    suffix = enc['ids'][Lc:]; ans = enc['answer_ids']
    cache = make_cache(kv); phys = info['phys']
    reset_peak(dev)
    # teacher-forced: suffix + answer[:-1]; logits at suffix end predict answer[0], ...
    sync(dev); t = time.perf_counter()
    logits = forward(model, cache, suffix + ans[:-1], Lc, phys, dev, all_logits=True)
    sync(dev); tf_s = time.perf_counter() - t
    lp = log_softmax32(logits[S - 1:S - 1 + len(ans)])
    nll = float(-lp[torch.arange(len(ans)), torch.as_tensor(ans, device=dev)].mean())
    res = dict(answer_nll=nll, teacher_forced_s=tf_s, first_token_logprob=float(lp[0, ans[0]]))
    if ref_lp is not None:
        kl = (ref_lp.exp() * (ref_lp - lp)).sum(-1)
        res.update(kl_post_prefill=float(kl[0]), kl_teacher_forced_mean=float(kl.mean()),
                   top1_agree_post_prefill=bool(ref_lp[0].argmax() == lp[0].argmax()))
    cache.crop(phys)
    if info.get('qlen') is not None:
        info['qlen'] = (Lc // G) * G
    # greedy generation
    sync(dev); t = time.perf_counter()
    logits = forward(model, cache, suffix, Lc, phys, dev)
    sync(dev); suffix_s = time.perf_counter() - t
    tail_blocks = quantize_tail(cache, info, method, cfg)
    gen, step_ts, pos, ph = [], [], Lc + S, phys + S
    nxt = int(logits[-1].argmax())
    for _ in range(cfg['c_max_new']):
        gen.append(nxt)
        if nxt in eos_ids:
            break
        sync(dev); t = time.perf_counter()
        logits = forward(model, cache, [nxt], pos, ph, dev)
        sync(dev); step_ts.append(time.perf_counter() - t)
        pos += 1; ph += 1
        tail_blocks += quantize_tail(cache, info, method, cfg)
        nxt = int(logits[-1].argmax())
    text = tok.decode(gen, skip_special_tokens=True)
    pred = extract_code(text)
    n_new = S + len(step_ts)                                            # suffix + generated tokens appended
    res.update(generation=text, generated_ids=gen, prediction=pred, correct=pred == enc['code'],
               suffix_forward_s=suffix_s, decode_steps=len(step_ts),
               decode_ms_per_token=float(np.mean(step_ts) * 1e3) if step_ts else None,
               peak_alloc_MiB=torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == 'cuda' else None,
               decode_time_tail_blocks_quantized=tail_blocks,
               shared_decode_component_tokens=n_new,
               physical_cache_tokens_end=cache_len(cache))
    del cache
    return res, (lp if method == 'fp16' else None)
