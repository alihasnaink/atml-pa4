"""Model loading, a minimal LoRA implementation (frozen FP16 backbone, FP32 adapters), adapter merging and
the autocast context shared by training, rollouts and the unmerged-adapter timing."""
from __future__ import annotations

import contextlib, math, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import sync


def amp_ctx(dev, enabled=True):
    """FP16 autocast on CUDA (needed whenever FP32 adapters sit on an FP16 backbone); no-op on CPU."""
    if enabled and dev.type == 'cuda':
        return torch.autocast('cuda', dtype=torch.float16)
    return contextlib.nullcontext()


def _tiny(tok_len, hidden, layers, seed, dev, dtype):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    mcfg = Qwen2Config(vocab_size=151936, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                       num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096,
                       tie_word_embeddings=True)
    mcfg._attn_implementation = 'sdpa'
    m = Qwen2ForCausalLM(mcfg)
    with torch.no_grad():                                   # sharper, less uniform toy distributions
        m.lm_head.weight.mul_(3.0)
    return m.to(dev, dtype).eval()


def load_model(cfg, which, dev, revision=None):
    """which: 'target' or 'draft'. Smoke mode builds tiny random Qwen2 models with the real vocabulary size."""
    from transformers import AutoModelForCausalLM
    dtype = getattr(torch, cfg['dtype'])
    if cfg['mode'] == 'smoke':
        return _tiny(None, 128 if which == 'target' else 64, 2, cfg['seed'] + (0 if which == 'target' else 1),
                     dev, dtype)
    mid = cfg['target_id'] if which == 'target' else cfg['draft_id']
    m = AutoModelForCausalLM.from_pretrained(mid, revision=revision, dtype=dtype,
                                             attn_implementation=cfg['attn_implementation'])
    m = m.to(dev).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def load_tokenizers(cfg, revs):
    from transformers import AutoTokenizer
    if cfg['mode'] == 'smoke':                              # real Instruct tokenizer from the local HF cache
        t = AutoTokenizer.from_pretrained(cfg['draft_id'])
        return t, t
    return (AutoTokenizer.from_pretrained(cfg['target_id'], revision=revs.get('model_target')),
            AutoTokenizer.from_pretrained(cfg['draft_id'], revision=revs.get('model_draft')))


def eos_ids_of(model, tok):
    eos = model.generation_config.eos_token_id if model.generation_config is not None else None
    ids = list(eos) if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else [])
    for t in (tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')):
        if isinstance(t, int) and t >= 0 and t not in ids:
            ids.append(t)
    return tuple(ids)


def generation_config_record(model):
    gc = model.generation_config
    return {k: getattr(gc, k, None) for k in ('do_sample', 'temperature', 'top_p', 'top_k', 'repetition_penalty',
                                              'eos_token_id', 'pad_token_id')} if gc is not None else {}


# ---- LoRA ---------------------------------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """y = W x + b + (alpha/r) * B A x with frozen W (FP16) and trainable A, B (FP32). A ~ U(-1/sqrt(d_in),
    1/sqrt(d_in)) (the kaiming-uniform(a=sqrt 5) bound used by common LoRA implementations), B = 0."""

    def __init__(self, base: nn.Linear, r, alpha, gen):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        dev = base.weight.device
        a = torch.empty(r, base.in_features, dtype=torch.float32)
        bound = 1.0 / math.sqrt(base.in_features)
        a.uniform_(-bound, bound, generator=gen)
        self.lora_A = nn.Parameter(a.to(dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))

    def forward(self, x):
        y = self.base(x)
        d = F.linear(F.linear(x.to(self.lora_A.dtype) if not torch.is_autocast_enabled() else x, self.lora_A),
                     self.lora_B)
        return y + (self.scale * d).to(y.dtype)


def _attn_modules(model, targets):
    for li, layer in enumerate(model.model.layers):
        for name in targets:
            yield li, name, layer.self_attn


def attach_lora(model, cfg, seed):
    """Wrap q/k/v/o projections of every layer; freeze everything else. Initialisation depends only on the
    training seed (identical for the off- and on-policy students of that seed)."""
    gen = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for li, name, attn in _attn_modules(model, cfg['lora_targets']):
        m = LoRALinear(getattr(attn, name), cfg['lora_r'], cfg['lora_alpha'], gen)
        setattr(attn, name, m)
        params += [m.lora_A, m.lora_B]
    return params


def lora_state(model):
    return {f'{li}.{name}.{k}': getattr(getattr(attn, name), k).detach().cpu().clone()
            for li, name, attn in _attn_modules(model, ['q_proj', 'k_proj', 'v_proj', 'o_proj'])
            if isinstance(getattr(attn, name), LoRALinear) for k in ('lora_A', 'lora_B')}


def load_lora(model, state, cfg):
    """Attach adapters (unmerged) and load trained values."""
    attach_lora(model, cfg, 0)
    for li, name, attn in _attn_modules(model, cfg['lora_targets']):
        m = getattr(attn, name)
        m.lora_A.data.copy_(state[f'{li}.{name}.lora_A']); m.lora_B.data.copy_(state[f'{li}.{name}.lora_B'])
        m.lora_A.requires_grad_(False); m.lora_B.requires_grad_(False)
    return model


@torch.no_grad()
def merge_lora_into(model, state, cfg):
    """W <- fp16(fp32(W) + (alpha/r) B A) on a fresh backbone. Returns the merge time in seconds."""
    dev = next(model.parameters()).device
    sync(dev); t = time.perf_counter()
    scale = cfg['lora_alpha'] / cfg['lora_r']
    for li, name, attn in _attn_modules(model, cfg['lora_targets']):
        lin = getattr(attn, name)
        A = state[f'{li}.{name}.lora_A'].to(dev, torch.float32)
        B = state[f'{li}.{name}.lora_B'].to(dev, torch.float32)
        lin.weight.copy_((lin.weight.float() + scale * (B @ A)).to(lin.weight.dtype))
    sync(dev)
    return time.perf_counter() - t


def param_counts(model, cfg):
    base = sum(p.numel() for n, p in model.named_parameters() if 'lora_' not in n)
    emb = model.get_input_embeddings().weight
    tied = model.lm_head.weight.data_ptr() == emb.data_ptr()
    per_layer = 0
    for name in cfg['lora_targets']:
        lin = getattr(model.model.layers[0].self_attn, name)
        lin = lin.base if isinstance(lin, LoRALinear) else lin
        per_layer += cfg['lora_r'] * (lin.in_features + lin.out_features)
    return dict(backbone_params=base, tied_embeddings=bool(tied), lora_params=per_layer * len(model.model.layers),
                lora_params_per_layer=per_layer, n_layers=len(model.model.layers))


def save_adapter(state, path, meta):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=state, meta=meta), path)


def load_adapter(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def adapter_path(ckpt, name):
    return Path(ckpt) / 'adapters' / f'{name}.pt'


def merged_dir(ckpt, name):
    return Path(ckpt) / 'merged' / name


def merge_and_save(cfg, name, dev, revs, ckpt):
    """Merge one adapter into a fresh FP16 backbone and keep that merged checkpoint on disk."""
    m = load_model(cfg, 'draft', dev, revs.get('model_draft'))
    secs = merge_lora_into(m, load_adapter(adapter_path(ckpt, name))['state'], cfg)
    t = time.perf_counter()
    m.save_pretrained(merged_dir(ckpt, name), safe_serialization=True)
    return m.eval(), dict(merge_s=secs, save_s=time.perf_counter() - t)


def load_draft_variant(cfg, name, dev, revs, ckpt, merged=True):
    """'original' -> the unchanged 0.5B draft. '<method>_s<seed>' -> the saved merged FP16 checkpoint
    (merged=True, the primary runtime path; merged on the fly if it was not saved) or the original backbone with
    the adapter attached unmerged (wrapper-overhead timing). Returns (model, info)."""
    info = dict(name=name, merged=None, merge_s=None)
    if name != 'original' and merged and merged_dir(ckpt, name).exists():
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(merged_dir(ckpt, name), dtype=getattr(torch, cfg['dtype']),
                                                 attn_implementation=cfg['attn_implementation']).to(dev)
        info['merged'] = 'saved'
    else:
        m = load_model(cfg, 'draft', dev, revs.get('model_draft'))
        if name != 'original':
            ad = load_adapter(adapter_path(ckpt, name))
            if merged:
                info.update(merged=True, merge_s=merge_lora_into(m, ad['state'], cfg))
            else:
                load_lora(m, ad['state'], cfg); info['merged'] = False
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval(), info
