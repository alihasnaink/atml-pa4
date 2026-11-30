"""Exact speculative sampling (Leviathan et al., 2023) and the matched target-only sampler.

Both models are wrapped in a *runner* with four operations: reset(prefill ids), extend(ids) -> next-token
probabilities after every fed position, crop(n) and length(). HFRunner implements them with a transformers
DynamicCache; MarkovRunner implements them for a toy Markov chain so the same engine is tested exactly.

Cache invariant (checked every round): before a round the target cache holds every committed token except the
last one (the *pending* token) and the draft cache holds a valid prefix of the committed tokens. A round:
  1. draft: feed the committed tokens it has not seen, then sample g = min(gamma, remaining - 1) proposals one
     pass at a time (stopping early after an EOS proposal: variable proposal length);
  2. target: one pass over [pending, d_1..d_g] -> p_1..p_{g+1};
  3. accept d_i while u_i * q_i(d_i) < p_i(d_i) (u ~ U[0,1), i.e. u < min(1, p/q)); at the first rejection
     sample from norm([p_k - q_k]_+); if all g are accepted, sample a bonus token from p_{g+1} (none if the
     last accepted proposal is EOS);
  4. rollback: crop the target to (committed before round) + k (pending + accepted proposals), crop the draft
     to its longest still-valid prefix."""
from __future__ import annotations

import time

import torch

from .models import amp_ctx


class Timer:
    """Synchronised wall-clock buckets. mark(name) attributes the time since the previous mark to `name`."""

    def __init__(self, dev):
        self.dev = dev
        self.b = {}
        self._sync(); self.t0 = self.last = time.perf_counter()

    def _sync(self):
        if self.dev.type == 'cuda':
            torch.cuda.synchronize(self.dev)

    def mark(self, name):
        self._sync()
        t = time.perf_counter()
        self.b[name] = self.b.get(name, 0.0) + (t - self.last)
        self.last = t

    def total(self):
        return self.last - self.t0


class HFRunner:
    def __init__(self, model, temperature=1.0, amp=False):
        self.model, self.T, self.amp = model, temperature, amp
        self.dev = next(model.parameters()).device
        self.cache = None

    @torch.no_grad()
    def _fwd(self, ids, keep):
        x = torch.as_tensor([ids], device=self.dev)
        with amp_ctx(self.dev, self.amp):
            out = self.model(input_ids=x, past_key_values=self.cache, use_cache=True, logits_to_keep=keep)
        return torch.softmax(out.logits[0].float() / self.T, -1)

    def reset(self, ids):
        from transformers import DynamicCache
        self.cache = DynamicCache()
        return self._fwd(list(ids), 1)[-1] if len(ids) else None

    def extend(self, ids):
        return self._fwd(list(ids), len(ids))

    def crop(self, n):
        if n < self.length():
            self.cache.crop(n)

    def length(self):
        return self.cache.get_seq_length()


class MarkovRunner:
    """Toy first-order Markov 'model': next-token distribution = M[last token]."""

    def __init__(self, M):
        self.M = M
        self.dev = M.device
        self.seq = []

    def reset(self, ids):
        self.seq = list(ids)
        return self.M[self.seq[-1]] if self.seq else None

    def extend(self, ids):
        self.seq += list(ids)
        return self.M[torch.as_tensor(list(ids), device=self.dev)]

    def crop(self, n):
        self.seq = self.seq[:n]

    def length(self):
        return len(self.seq)


def _sample(p, gen):
    return int(torch.multinomial(p, 1, generator=gen)[0])


def speculative_generate(target, draft, prompt, gamma, max_new, eos_ids, gen, ignore_eos=False,
                         residual='correct', timed=False):
    """Returns dict(tokens, reason, stats, rounds?, times?). residual='p' is the deliberately wrong negative
    control (samples the replacement token from p instead of the positive residual)."""
    eos = set() if ignore_eos else set(eos_ids)
    dev = target.dev
    tm = Timer(dev) if timed else None
    target.reset(prompt[:-1]); draft.reset(prompt[:-1])
    if tm: tm.mark('prefill')
    seq = list(prompt); dl = len(prompt) - 1
    out, reason = [], 'cap'
    st = dict(rounds=0, proposed=0, examined=0, accepted=0, draft_passes=0, target_passes=0, bonus=0,
              residual=0, cache_violations=0, full_accept_rounds=0)
    per_round = []
    while len(out) < max_new:
        g = min(gamma, max_new - len(out) - 1)
        props, qs = [], []
        if g > 0:                                                    # 1. draft proposals
            feed = seq[dl:]
            for _ in range(g):
                q = draft.extend(feed)[-1]
                d = _sample(q, gen)
                props.append(d); qs.append(q); feed = [d]
                st['draft_passes'] += 1
                if d in eos:
                    break
        ge = len(props)
        if tm: tm.mark('draft')
        P = target.extend([seq[-1]] + props)                         # 2. one target verification pass
        st['target_passes'] += 1
        if tm: tm.mark('verify')
        k = 0                                                        # 3. accept / residual / bonus
        if ge:
            Q = torch.stack(qs); d = torch.as_tensor(props, device=P.device)
            idx = torch.arange(ge, device=P.device)
            u = torch.rand(ge, generator=gen, device=P.device)
            acc = u * Q[idx, d] < P[idx, d]
            k = int(acc.int().cumprod(0).sum())
        if k < ge:
            if residual == 'correct':
                r = (P[k] - Q[k]).clamp_min(0); s = r.sum()
                r = r / s if float(s) > 0 else P[k]
            else:
                r = P[k]
            new = _sample(r, gen); st['residual'] += 1
        elif ge and props[-1] in eos:
            new = None
        else:
            new = _sample(P[ge], gen); st['bonus'] += int(ge > 0)
        if tm: tm.mark('accept')
        emitted = props[:k] + ([new] if new is not None else [])
        stop = False
        for j, t in enumerate(emitted):
            if t in eos:
                emitted, stop = emitted[:j + 1], True
                break
        target.crop(len(seq) + k)                                    # 4. rollback / advance
        if ge:
            dl = len(seq) + min(k, ge - 1)
            draft.crop(dl)
        if tm: tm.mark('cache')
        seq += emitted; out += emitted
        if not stop and (target.length() != len(seq) - 1 or draft.length() != dl):
            st['cache_violations'] += 1
        st['rounds'] += 1; st['proposed'] += ge; st['accepted'] += k
        st['examined'] += min(k + 1, ge); st['full_accept_rounds'] += int(ge > 0 and k == ge)
        per_round.append((ge, k, len(emitted)))
        if tm: tm.mark('host')
        if stop:
            reason = 'eos'
            break
    if len(out) > max_new:                                           # cannot happen by construction
        raise AssertionError('speculative sampler emitted more than max_new tokens')
    res = dict(tokens=out, reason=reason, n=len(out), stats=st, per_round=per_round)
    if tm:
        res['times'] = dict(tm.b, total=tm.total())
    return res


def target_generate(target, prompt, max_new, eos_ids, gen, ignore_eos=False, timed=False):
    """Matched target-only ancestral sampler (same runner, same probabilities, one target pass per token)."""
    eos = set() if ignore_eos else set(eos_ids)
    tm = Timer(target.dev) if timed else None
    target.reset(prompt[:-1])
    if tm: tm.mark('prefill')
    pending, out, reason = prompt[-1], [], 'cap'
    while len(out) < max_new:
        p = target.extend([pending])[0]
        if tm: tm.mark('target_fwd')
        pending = _sample(p, gen); out.append(pending)
        if tm: tm.mark('sample')
        if pending in eos:
            reason = 'eos'
            break
    res = dict(tokens=out, reason=reason, n=len(out), stats=dict(target_passes=len(out)))
    if tm:
        res['times'] = dict(tm.b, total=tm.total())
    return res
