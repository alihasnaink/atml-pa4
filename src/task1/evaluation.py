"""Quality and runtime measurements: windowed perplexity, zero-shot HellaSwag, latency/memory,
greedy continuations, and the per-condition evaluation bundle."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from ..common import sync, reset_peak, peak_mib, alloc_mib


@torch.no_grad()
def window_nll(ws, wins, bs=None):
    """Per window: summed NLL and number of scored tokens. Token t is predicted from tokens < t of the same
    window; the first token of each window is never scored; windows share no state."""
    bs = bs or ws.cfg['eval_bs']
    nll = np.zeros(len(wins)); cnt = np.zeros(len(wins), dtype=np.int64)
    order = sorted(range(len(wins)), key=lambda i: -len(wins[i]))
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        T = max(len(wins[i]) for i in idx)
        ids = torch.full((len(idx), T), ws.pad_id, dtype=torch.long)
        att = torch.zeros((len(idx), T), dtype=torch.long)
        for j, i in enumerate(idx):
            ids[j, :len(wins[i])] = torch.tensor(wins[i]); att[j, :len(wins[i])] = 1
        ids, att = ids.to(ws.dev), att.to(ws.dev)
        logits = ws.model(input_ids=ids, attention_mask=att, use_cache=False).logits
        lp = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1),
                             reduction='none').view(len(idx), T - 1)
        m = att[:, 1:].float()
        per, c = (lp * m).sum(1).cpu().numpy(), m.sum(1).cpu().numpy()
        for j, i in enumerate(idx):
            nll[i], cnt[i] = per[j], int(c[j])
        del logits, lp
    assert np.isfinite(nll).all(), 'non-finite NLL'
    return nll, cnt


def ppl_summary(nll, cnt):
    return dict(N=int(cnt.sum()), mean_nll=float(nll.sum() / cnt.sum()),
                ppl=float(np.exp(nll.sum() / cnt.sum())), n_windows=int(len(cnt)))


def dev_ppl(ws):
    return ppl_summary(*window_nll(ws, ws.dev_wins))


def calib_nll(ws):
    nll, cnt = window_nll(ws, ws.calib_wins)
    return float(nll.sum() / cnt.sum())


@torch.no_grad()
def hs_loglik(ws, items):
    """Conditional log-likelihood of each of the four endings."""
    seqs = [(i, j, c + t, len(c), len(t)) for i, it in enumerate(items) for j, (c, t) in enumerate(it['enc'])]
    order = sorted(range(len(seqs)), key=lambda z: -len(seqs[z][2]))
    ll = np.zeros((len(items), 4))
    bs = ws.cfg['hs_seq_bs']
    for s in range(0, len(order), bs):
        batch = [seqs[z] for z in order[s:s + bs]]
        T = max(len(x[2]) for x in batch) - 1
        ids = torch.full((len(batch), T), ws.pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for b, (_, _, full, _, _) in enumerate(batch):
            ids[b, :len(full) - 1] = torch.tensor(full[:-1]); att[b, :len(full) - 1] = 1
        logits = ws.model(input_ids=ids.to(ws.dev), attention_mask=att.to(ws.dev), use_cache=False).logits
        for b, (i, j, full, lc, lt) in enumerate(batch):
            rows = logits[b, lc - 1: lc - 1 + lt].float().log_softmax(-1)
            tgt = torch.tensor(full[lc:], device=ws.dev)
            ll[i, j] = rows.gather(1, tgt[:, None]).sum().item()
        del logits
    return ll


def hs_metrics(ll, items):
    """acc = argmax log-likelihood; acc_norm = argmax log-likelihood / ending character length."""
    gold = np.array([it['gold'] for it in items]); clen = np.array([it['clen'] for it in items])
    return dict(n=len(items), acc=float((ll.argmax(1) == gold).mean()),
                acc_norm=float(((ll / clen).argmax(1) == gold).mean()))


def _stats(ts):
    a = np.array(ts) * 1000
    return dict(mean_ms=float(a.mean()), std_ms=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                median_ms=float(np.median(a)), min_ms=float(a.min()), reps=len(a))


@torch.no_grad()
def greedy(ws, prompt, n_new):
    out = ws.model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    pkv, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    toks = [nxt]
    for _ in range(n_new - 1):
        out = ws.model(input_ids=nxt, past_key_values=pkv, use_cache=True, logits_to_keep=1)
        pkv, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
        toks.append(nxt)
    return torch.cat(toks, 1)


@torch.no_grad()
def measure_latency(ws):
    """Batch-1 latency of the weights as loaded. Pruned (zero) and fake-quantized weights run the same
    dense FP16 kernels as the baseline."""
    cfg, m, dev = ws.cfg, ws.model, ws.dev
    res = dict(unit='ms', batch=1, warmup=cfg['latency_warmup'], weights_allocated_MiB=alloc_mib(dev))
    for Lp in cfg['prefill_lens']:
        ids = ws.lat_ids[:, :Lp].to(dev)
        for _ in range(cfg['latency_warmup']):
            m(input_ids=ids, use_cache=False, logits_to_keep=1)
        sync(dev); reset_peak(dev); ts = []
        for _ in range(cfg['latency_reps']):
            sync(dev); t0 = time.perf_counter()
            m(input_ids=ids, use_cache=False, logits_to_keep=1)
            sync(dev); ts.append(time.perf_counter() - t0)
        res[f'prefill_{Lp}'] = dict(**_stats(ts), peak_alloc_MiB=peak_mib(dev))
    ids = ws.lat_ids[:, :cfg['decode_prompt_len']].to(dev)
    n = cfg['decode_tokens']; ts = []; reset_peak(dev)
    for rep in range(cfg['latency_warmup'] + cfg['latency_reps']):
        out = m(input_ids=ids, use_cache=True, logits_to_keep=1)            # untimed prefill
        pkv, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
        sync(dev); t0 = time.perf_counter()
        for _ in range(n):
            out = m(input_ids=nxt, past_key_values=pkv, use_cache=True, logits_to_keep=1)
            pkv, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
        sync(dev)
        if rep >= cfg['latency_warmup']:
            ts.append(time.perf_counter() - t0)
        del pkv, out
    d = _stats(ts)
    res['decode'] = dict(**d, tokens=n, prompt_len=cfg['decode_prompt_len'], per_token_ms=d['mean_ms'] / n,
                         peak_alloc_MiB=peak_mib(dev))
    return res


def continuations(ws):
    out = []
    for p in ws.cont_prompts:
        gen = greedy(ws, torch.tensor([p], device=ws.dev), ws.cfg['continuation_new_tokens'])[0].tolist()
        out.append(dict(prompt=ws.tok.decode(p), greedy_continuation=ws.tok.decode(gen)))
    return out


def evaluate(ws, name, hs_n):
    """Full measurement bundle for the weights currently loaded; per-example arrays go to per_example/."""
    pe = ws.out / 'per_example'
    r = {}
    nnz = ws.count_nnz()
    r['eligible_nonzeros'] = sum(nnz.values()); r['eligible_params'] = ws.n_elig
    r['achieved_sparsity'] = 1 - r['eligible_nonzeros'] / ws.n_elig
    for suite, wins in [('wikitext2', ws.wiki_wins), ('c4val', ws.c4_wins)]:
        t0 = time.perf_counter(); nll, cnt = window_nll(ws, wins)
        np.savez_compressed(pe / f'{name}__{suite}.npz', nll=nll, cnt=cnt)
        r[suite] = dict(**ppl_summary(nll, cnt), eval_s=time.perf_counter() - t0)
    r['dev_c4'] = dev_ppl(ws)
    items = ws.hs_items[:hs_n]
    t0 = time.perf_counter(); ll = hs_loglik(ws, items)
    np.savez_compressed(pe / f'{name}__hellaswag.npz', ll=ll, order=np.array([it['order'] for it in items]),
                        gold=np.array([it['gold'] for it in items]), clen=np.array([it['clen'] for it in items]))
    r['hellaswag'] = dict(**hs_metrics(ll, items), subset='full' if hs_n == ws.cfg['hs_full'] else 'diagnostic',
                          eval_s=time.perf_counter() - t0)
    nd = min(ws.cfg['hs_diag'], hs_n)
    r['hellaswag_diag'] = hs_metrics(ll[:nd], items[:nd])
    r['latency'] = measure_latency(ws)
    r['continuations'] = continuations(ws)
    return r
