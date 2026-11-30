"""Steps 2, 6, 7: speculative execution measurements and standalone draft quality.

* microbench: isolated single-token decode cost of target and draft and the cost of a (gamma+1)-token target
  verification pass at several context lengths -> c(L) and v_gamma(L).
* bench_condition: one (draft, gamma, repetition) condition over the held-out prompts, EOS-aware with a 64-token
  cap. For every prompt the speculative run and an adjacent target-only run with the same runner code are timed
  with synchronised timers; their order alternates by prompt and repetition (counterbalanced). Speculative seeds
  depend only on (prompt, repetition, gamma), so all drafts are paired on identical random streams.
* merge_check: merged FP16 vs unmerged (FP16 backbone + FP32 adapters under autocast) logits.
* standalone_quality: each model sampled alone at temperature 1 with answer-appropriate caps (512 math /
  32 short form); measures the draft as a model, never used to rank speculative runs."""
from __future__ import annotations

import statistics, time
from pathlib import Path

import torch

from ..common import read_jsonl, sync, reset_peak, peak_mib
from . import data as D
from .distill import seed_of, write_jsonl_gz
from .sampling import sample_in_batches
from .specdec import HFRunner, speculative_generate, target_generate


# ---- isolated decode costs ----------------------------------------------------------------------------------
@torch.no_grad()
def microbench(models, base_ids, cfg, dev, gammas):
    """models: {label: (model, amp)}. Context of length L built by tiling a real chat prompt."""
    rows = []
    reps = cfg['micro_reps']
    for label, (m, amp) in models.items():
        r = HFRunner(m, amp=amp)
        for L in cfg['micro_lengths']:
            ids = (base_ids * (L // len(base_ids) + 2))[:L + 8]
            ctx, extra = ids[:L], ids[L:L + 8]
            r.reset(ctx)
            for ntok in [1] + ([g + 1 for g in gammas] if label == 'target' else []):
                for _ in range(cfg['micro_warmup']):
                    r.extend(extra[:ntok]); r.crop(L)
                ts = []
                for _ in range(reps):
                    sync(dev); t = time.perf_counter()
                    r.extend(extra[:ntok])
                    sync(dev); ts.append(time.perf_counter() - t)
                    r.crop(L)
                rows.append(dict(model=label, context=L, n_tokens=ntok, median_s=statistics.median(ts),
                                 mean_s=statistics.fmean(ts), min_s=min(ts), reps=reps))
    return rows


def cost_ratios(rows, gammas):
    """c(L) = draft single step / target single step; v_gamma(L) = target (gamma+1)-token pass / target step."""
    out = []
    get = {(r['model'], r['context'], r['n_tokens']): r['median_s'] for r in rows}
    for L in sorted({r['context'] for r in rows}):
        t1 = get.get(('target', L, 1))
        rec = dict(context=L, target_step_s=t1)
        for lab in sorted({r['model'] for r in rows if r['model'] != 'target'}):
            if (lab, L, 1) in get:
                rec[f'c_{lab}'] = get[(lab, L, 1)] / t1
        for g in gammas:
            rec[f'v_{g}'] = get[('target', L, g + 1)] / t1
        out.append(rec)
    return out


# ---- paired speculative / target-only benchmark -------------------------------------------------------------
def _spec_row(r, prefix):
    st, tm = r['stats'], r['times']
    row = {f'{prefix}_n': r['n'], f'{prefix}_reason': r['reason']}
    row.update({f'{prefix}_{k}': v for k, v in st.items()})
    for k in ('prefill', 'draft', 'verify', 'accept', 'cache', 'host', 'target_fwd', 'sample'):
        if k in tm:
            row[f'{prefix}_t_{k}'] = tm[k]
    row[f'{prefix}_t_total'] = tm['total']
    row[f'{prefix}_t_decode'] = tm['total'] - tm.get('prefill', 0.0)
    return row


def bench_condition(tR, dR, prompts, enc, draft_name, gamma, rep, cfg, dev, eos_ids, path, cap, ignore_eos=False,
                    flip=0, tag='primary'):
    if Path(path).exists():
        return read_jsonl(path)
    sync(dev); t_w = time.perf_counter()
    for w in range(cfg['warmup_prompts']):                          # warm-up (timed, not part of the rows' metrics)
        g = torch.Generator(device=dev).manual_seed(999 + w)
        speculative_generate(tR, dR, enc[w], gamma, min(cap, 16), eos_ids, g, ignore_eos=ignore_eos, timed=True)
        target_generate(tR, enc[w], min(cap, 16), eos_ids, g, ignore_eos=ignore_eos, timed=True)
    sync(dev); warmup_s = time.perf_counter() - t_w
    rows = []
    for i, (p, ids) in enumerate(zip(prompts, enc)):
        target_first = (i + rep + flip) % 2 == 0
        res = {}
        for which in (('tgt', 'spec') if target_first else ('spec', 'tgt')):
            reset_peak(dev)
            if which == 'spec':
                g = torch.Generator(device=dev).manual_seed(seed_of('spec', p['id'], rep, gamma, tag))
                r = speculative_generate(tR, dR, ids, gamma, cap, eos_ids, g, ignore_eos=ignore_eos, timed=True)
            else:
                g = torch.Generator(device=dev).manual_seed(seed_of('tgt', p['id'], rep, gamma, tag, draft_name))
                r = target_generate(tR, ids, cap, eos_ids, g, ignore_eos=ignore_eos, timed=True)
            r['peak_mib'] = peak_mib(dev)
            res[which] = r
        row = dict(tag=tag, prompt_id=p['id'], domain=p['domain'], draft=draft_name, gamma=gamma, rep=rep,
                   order='target_first' if target_first else 'spec_first', prompt_len=len(ids), cap=cap,
                   ignore_eos=ignore_eos, condition_warmup_s=warmup_s, spec_peak_mib=res['spec']['peak_mib'], tgt_peak_mib=res['tgt']['peak_mib'])
        row.update(_spec_row(res['spec'], 'spec')); row.update(_spec_row(res['tgt'], 'tgt'))
        row['spec_tokens'] = res['spec']['tokens']; row['tgt_tokens'] = res['tgt']['tokens']
        row['per_round'] = res['spec']['per_round']
        rows.append(row)
    write_jsonl_gz(path, rows)
    return rows


def condition_order(drafts, gammas, reps):
    """Counterbalanced schedule: repetition 0 runs drafts forward with gammas ascending, repetition 1 runs
    drafts reversed with gammas descending."""
    out = []
    for rep in range(reps):
        ds = drafts if rep % 2 == 0 else drafts[::-1]
        gs = gammas if rep % 2 == 0 else gammas[::-1]
        for d in ds:
            for g in gs:
                out.append((d, g, rep))
    return out


# ---- merged vs unmerged ---------------------------------------------------------------------------------------
@torch.no_grad()
def merge_check(merged, unmerged, enc_list, dev, n_last=32):
    diffs, kls, agree, n = [], [], 0, 0
    for ids in enc_list:
        x = torch.as_tensor([ids], device=dev)
        a = merged(input_ids=x, logits_to_keep=n_last).logits[0].float()
        with torch.autocast('cuda', dtype=torch.float16) if dev.type == 'cuda' else torch.no_grad():
            b = unmerged(input_ids=x, logits_to_keep=n_last).logits[0].float()
        diffs.append(float((a - b).abs().max()))
        la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
        kls.append(float((lb.exp() * (lb - la)).sum(-1).mean()))
        agree += int((a.argmax(-1) == b.argmax(-1)).sum()); n += a.shape[0]
    return dict(max_abs_logit_diff=max(diffs), mean_kl_unmerged_to_merged=sum(kls) / len(kls),
                argmax_agreement=agree / n, n_prompts=len(enc_list), positions_per_prompt=n_last)


# ---- standalone quality --------------------------------------------------------------------------------------
def standalone_quality(model, name, prompts, tok, eos_ids, cfg, path, amp=False):
    if Path(path).exists():
        return read_jsonl(path)
    rows = []
    for rep in range(cfg['quality_reps']):
        for dom_math in (True, False):
            ps = [p for p in prompts if (p['domain'] == 'math') == dom_math]
            if not ps:
                continue
            cap = cfg['quality_cap_math'] if dom_math else cfg['quality_cap_short']
            enc = [D.encode_prompt(tok, p['text']) for p in ps]
            seeds = [seed_of('quality', p['id'], rep) for p in ps]
            t = time.perf_counter()
            res = sample_in_batches(model, enc, cap, eos_ids, seeds, tok.pad_token_id, cfg['quality_batch'],
                                    temperature=cfg['temperature'], amp=amp)
            secs = time.perf_counter() - t
            for p, r in zip(ps, res):
                text = tok.decode(r['tokens'], skip_special_tokens=True)
                sc = D.score_response(text, p)
                rows.append(dict(model=name, rep=rep, prompt_id=p['id'], domain=p['domain'], cap=cap, n=r['n'],
                                 truncated=r['reason'] == 'cap', batch_seconds=secs, text=text, **sc))
    write_jsonl_gz(path, rows)
    return rows
