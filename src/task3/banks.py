"""Step 5: fixed prefix banks and distribution alignment on common prefixes.

Banks: the supplied 'teacher' and 'original_draft' banks (setup_data.py --prefix-banks), the exact-speculative
consistency bank produced by this task's sampler with the original draft at gamma = 4, a pure temperature-1
target-only bank from the same runner code (consistency control without the repetition penalty that HF
generate() inherits from the Qwen generation_config), and one frozen own-policy bank per trained student.
All generated banks reuse the supplied script's seed formula and position-selection rule (8 positions in
[1,16], 8 in [17,32], 16 in [33,64], 16 in [65,192], keyed by prompt id and bank name).

Every draft is scored on every bank with the same prefix IDs and positions: forward KL(p||q), reverse KL(q||p),
TV, greedy agreement and expected one-token acceptance 1 - TV, all at temperature 1 over the full vocabulary."""
from __future__ import annotations

import csv, gzip, random, time

import torch

from ..common import jdump, read_jsonl
from . import data as D
from .config import SPEC_BANK
from .sampling import sample_in_batches
from .specdec import HFRunner, speculative_generate
from .distill import seed_of, write_jsonl_gz

BANK_BINS = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]


def bank_seed(j, which):
    if which == 'teacher':
        return 6304 + 10007 * j
    if which == 'original_draft':
        return 6304 + 10007 * j + 123
    return 6304 + 10007 * j + 1 + seed_of('bank', which) % 9973


def bank_records(pid, domain, prompt, seq, which, seed):
    """Identical selection rule to setup_data.prefix_banks()."""
    rng = random.Random(f'PA4-banks-v1:6304:{pid}:{which}')
    positions = []
    for lo, hi, n in BANK_BINS:
        cand = list(range(lo, min(hi, len(seq)) + 1))
        positions.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return [dict(prompt_id=pid, domain=domain, bank=which, position=pos, prompt=prompt,
                 response_prefix_token_ids=seq[:pos - 1], source_length=len(seq), source_generation_seed=seed)
            for pos in positions]


def own_dir(out):
    d = out / 'banks'; d.mkdir(parents=True, exist_ok=True)
    return d


def generate_sampled_bank(model, which, prompts, tok, eos_ids, cfg, out, amp=False):
    """Own-policy (or pure-target) bank with the batched sampler: one sequence per prompt, cap 192."""
    path = own_dir(out) / f'bank_{which}.jsonl.gz'
    if path.exists():
        return read_jsonl(path)
    enc = [D.encode_prompt(tok, p['text']) for p in prompts]
    seeds = [bank_seed(p['order'], which) for p in prompts]
    t = time.perf_counter()
    res = sample_in_batches(model, enc, cfg['bank_cap'], eos_ids, seeds, tok.pad_token_id, cfg['bank_batch'],
                            temperature=cfg['temperature'], amp=amp)
    secs = time.perf_counter() - t
    recs, src = [], []
    for p, s, r in zip(prompts, seeds, res):
        recs += bank_records(p['id'], 'math' if p['domain'] == 'math' else 'short', p['text'], r['tokens'], which, s)
        src.append(dict(bank=which, prompt_id=p['id'], seed=s, tokens=r['tokens'], reason=r['reason']))
    write_jsonl_gz(own_dir(out) / f'sources_{which}.jsonl.gz', src)
    write_jsonl_gz(path, recs)
    jdump(dict(bank=which, seconds=secs, n_prompts=len(prompts), n_records=len(recs)),
          own_dir(out) / f'bank_{which}_meta.json')
    return recs


def generate_spec_bank(target, draft, prompts, tok, eos_ids, cfg, out, dev):
    """Exact speculative sampling with the original draft at gamma = bank_gamma, cap 192, EOS-aware."""
    which = SPEC_BANK
    path = own_dir(out) / f'bank_{which}.jsonl.gz'
    if path.exists():
        return read_jsonl(path)
    tR, dR = HFRunner(target, cfg['temperature']), HFRunner(draft, cfg['temperature'])
    recs, src = [], []
    t = time.perf_counter()
    for p in prompts:
        s = bank_seed(p['order'], which)
        gen = torch.Generator(device=dev).manual_seed(s)
        r = speculative_generate(tR, dR, D.encode_prompt(tok, p['text']), cfg['bank_gamma'], cfg['bank_cap'],
                                 eos_ids, gen)
        recs += bank_records(p['id'], 'math' if p['domain'] == 'math' else 'short', p['text'], r['tokens'], which, s)
        src.append(dict(bank=which, prompt_id=p['id'], seed=s, tokens=r['tokens'], reason=r['reason'],
                        stats=r['stats']))
    secs = time.perf_counter() - t
    write_jsonl_gz(own_dir(out) / f'sources_{which}.jsonl.gz', src)
    write_jsonl_gz(path, recs)
    jdump(dict(bank=which, seconds=secs, n_prompts=len(prompts), n_records=len(recs)),
          own_dir(out) / f'bank_{which}_meta.json')
    return recs


def load_supplied(data_repo, prompt_ids):
    keep = set(prompt_ids)
    return [r for r in read_jsonl(D.bank_path(data_repo)) if r['prompt_id'] in keep]


# ---- alignment metrics ---------------------------------------------------------------------------------------
def _logp(model, ids, keep, dev, amp=False):
    from .models import amp_ctx
    x = torch.as_tensor([ids], device=dev)
    with amp_ctx(dev, amp):
        lg = model(input_ids=x, use_cache=False, logits_to_keep=keep).logits[0]
    return torch.log_softmax(lg.float(), -1)


@torch.no_grad()
def evaluate_banks(records, target, drafts, tok, prompts_by_id, dev, out, n_disagree=3):
    """records: bank records (any banks). drafts: {name: model}. Writes per-position metrics (one row per
    bank x prefix x draft) and per-(bank, prompt) consistency statistics."""
    groups = {}
    for r in records:
        groups.setdefault((r['bank'], r['prompt_id']), []).append(r)
    dpath = own_dir(out).parent / 'alignment'
    dpath.mkdir(parents=True, exist_ok=True)
    rows, cons, examples = [], [], []
    names = list(drafts)
    # disagreement examples: teacher bank, first n prompts of each domain (by id), first position where the
    # original draft's argmax differs from the target's argmax
    pick = {}
    for dom in ('math', 'familiar', 'shifted'):
        ids = sorted(pid for pid, p in prompts_by_id.items() if p['domain'] == dom)
        for pid in ids[:n_disagree]:
            pick[pid] = True
    t0 = time.time()
    for (bank, pid), recs in sorted(groups.items()):
        p = prompts_by_id[pid]
        recs = sorted(recs, key=lambda r: r['position'])
        longest = recs[-1]['response_prefix_token_ids']
        nested = all(r['response_prefix_token_ids'] == longest[:r['position'] - 1] for r in recs)
        ids = D.encode_prompt(tok, p['text'])
        maxpos = recs[-1]['position']
        if not nested:                                              # never expected; recorded if it happens
            print('WARNING non-nested prefixes', bank, pid, flush=True)
        pos = torch.as_tensor([r['position'] - 1 for r in recs], device=dev)
        tl_all = _logp(target, ids + longest, maxpos, dev)          # predicts response tokens 1..maxpos
        tl = tl_all[pos]
        tp = tl.exp()
        ent = -(tp * tl).sum(-1)
        targ_top = tl.argmax(-1)
        # consistency statistics on the saved prefix tokens at positions <= 64
        n64 = min(len(longest), 64)
        if n64:
            tok_lp = tl_all[torch.arange(n64, device=dev), torch.as_tensor(longest[:n64], device=dev)]
            cons.append(dict(bank=bank, prompt_id=pid, domain=p['domain'], source_length=recs[-1]['source_length'],
                             n_tokens_1_64=n64, mean_target_nll_1_64=float(-tok_lp.mean()),
                             mean_target_entropy_bank_pos=float(ent.mean()), n_positions=len(recs)))
        per = {}
        for name in names:
            dl = _logp(drafts[name], ids + longest, maxpos, dev)[pos]
            dp = dl.exp()
            fkl = (tp * (tl - dl)).sum(-1); rkl = (dp * (dl - tl)).sum(-1)
            tv = 0.5 * (tp - dp).abs().sum(-1); agree = (dl.argmax(-1) == targ_top)
            per[name] = (dl, dp, tv)
            for i, r in enumerate(recs):
                rows.append(dict(bank=bank, prompt_id=pid, domain=p['domain'], position=r['position'], draft=name,
                                 fkl=float(fkl[i]), rkl=float(rkl[i]), tv=float(tv[i]), agree=int(agree[i]),
                                 exp_acc=float(1 - tv[i]), target_entropy=float(ent[i])))
        if bank == 'teacher' and pid in pick and 'original' in per:
            dis = (per['original'][0].argmax(-1) != targ_top).nonzero().flatten()
            if len(dis):
                i = int(dis[0])
                ex = dict(prompt_id=pid, domain=p['domain'], position=recs[i]['position'],
                          prefix_tail=tok.decode(recs[i]['response_prefix_token_ids'][-30:]),
                          target_top3=[(tok.decode([int(t)]), float(tp[i, t])) for t in tp[i].topk(3).indices])
                for name in names:
                    dl, dp, tv = per[name]
                    ex[name] = dict(top3=[(tok.decode([int(t)]), float(dp[i, t])) for t in dp[i].topk(3).indices],
                                    q_of_target_argmax=float(dp[i, targ_top[i]]), tv=float(tv[i]))
                examples.append(ex)
    with gzip.open(dpath / 'alignment_positions.csv.gz', 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(dpath / 'consistency_prompts.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cons[0])); w.writeheader(); w.writerows(cons)
    jdump(examples, dpath / 'disagreement_examples.json')
    print(f'alignment: {len(rows)} rows, {len(groups)} (bank, prompt) groups, {time.time() - t0:.0f}s', flush=True)
    return rows
