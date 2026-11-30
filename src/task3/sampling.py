"""Batched ancestral sampling with a KV cache (left padding, per-row seeded generators). Used for the teacher
rollout pool, on-policy student rollouts, own-policy prefix banks and standalone answer-quality evaluation.
Temperature 1 / top-p 1 is plain sampling from softmax(logits); no repetition penalty or other processors."""
from __future__ import annotations

import torch

from .models import amp_ctx


@torch.no_grad()
def sample_batch(model, prompts, max_new, eos_ids, seeds, pad_id, temperature=1.0, greedy=False, amp=False,
                 ignore_eos=False, return_first_logits=False):
    """prompts: list of token-id lists. Returns one dict per row: tokens (incl. a final EOS if produced),
    reason ('eos' | 'cap'), n."""
    from transformers import DynamicCache
    dev = next(model.parameters()).device
    B = len(prompts)
    P = max(len(p) for p in prompts)
    ids = torch.full((B, P), pad_id, dtype=torch.long)
    mask = torch.zeros((B, P), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, P - len(p):] = torch.tensor(p); mask[i, P - len(p):] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    gens = [torch.Generator(device=dev).manual_seed(int(s)) for s in seeds]
    eos = torch.tensor(sorted(eos_ids), device=dev)
    cache = DynamicCache()
    with amp_ctx(dev, amp):
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True,
                    logits_to_keep=1)
    logits = out.logits[:, -1].float()
    first_logits = logits.clone() if return_first_logits else None
    last_pos = pos[:, -1]
    toks = torch.full((B, max_new), pad_id, dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    ended = torch.zeros(B, dtype=torch.bool, device=dev)
    n = 0
    for t in range(max_new):
        if greedy:
            nxt = logits.argmax(-1)
        else:
            probs = torch.softmax(logits / temperature, -1)
            nxt = torch.stack([torch.multinomial(probs[i], 1, generator=gens[i])[0] for i in range(B)])
        nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
        toks[:, t] = nxt; n = t + 1
        if not ignore_eos:
            hit = torch.isin(nxt, eos) & ~done
            ended |= hit; done |= hit
            if bool(done.all()):
                break
        if t == max_new - 1:
            break
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)     # finished rows keep decoding pads (ignored)
        last_pos = last_pos + 1
        with amp_ctx(dev, amp):
            out = model(input_ids=nxt[:, None], attention_mask=mask, position_ids=last_pos[:, None],
                        past_key_values=cache, use_cache=True)
        logits = out.logits[:, -1].float()
    toks, ended = toks[:, :n].cpu().tolist(), ended.cpu().tolist()
    eos_set = set(eos_ids)
    res = []
    for i in range(B):
        row = toks[i]
        if ended[i]:
            j = next(k for k, x in enumerate(row) if x in eos_set)
            row = row[:j + 1]
        res.append(dict(tokens=row, reason='eos' if ended[i] else 'cap', n=len(row)))
    if return_first_logits:
        return res, first_logits
    return res


def sample_in_batches(model, prompts, max_new, eos_ids, seeds, pad_id, batch, **kw):
    """sample_batch over consecutive chunks; prompts sorted by length inside the call order are not changed."""
    out = []
    for i in range(0, len(prompts), batch):
        out += sample_batch(model, prompts[i:i + batch], max_new, eos_ids, seeds[i:i + batch], pad_id, **kw)
    return out
