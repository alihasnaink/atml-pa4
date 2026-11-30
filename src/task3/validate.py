"""Step 1: sampler correctness. Toy multi-step Markov targets with exactly computable joint sequence laws
(Pearson chi-square, 100,000 fixed-seed sequences), a deliberately incorrect negative control, forced bonus /
forced rejection paths, EOS and final-token truncation; on the real models: split-prefill equivalence, cache
position consistency after speculative rounds, left-padding equivalence of the batched sampler, and the
speculative/target-only reference on the same prompt."""
from __future__ import annotations

import time

import numpy as np
import torch
from scipy.stats import chisquare

from ..common import jdump
from .specdec import MarkovRunner, HFRunner, speculative_generate, target_generate
from .sampling import sample_batch

MP = [[0.60, 0.30, 0.10], [0.20, 0.50, 0.30], [0.30, 0.30, 0.40]]   # toy target transitions
MQ = [[0.20, 0.40, 0.40], [0.50, 0.20, 0.30], [0.10, 0.60, 0.30]]   # toy draft transitions
START = 0
EOS = 3
MP_EOS = [[0.50, 0.25, 0.10, 0.15], [0.15, 0.45, 0.25, 0.15], [0.25, 0.25, 0.35, 0.15], [0, 0, 0, 1.0]]
MQ_EOS = [[0.20, 0.30, 0.20, 0.30], [0.45, 0.20, 0.30, 0.05], [0.10, 0.50, 0.30, 0.10], [0, 0, 0, 1.0]]


def exact_joint(M, L, eos=None):
    """{sequence: probability} for sequences started from START, stopping at EOS or after L tokens."""
    V = len(M)
    out = {}

    def rec(prev, seq, p):
        if len(seq) == L or (seq and eos is not None and seq[-1] == eos):
            out[tuple(seq)] = out.get(tuple(seq), 0.0) + p
            return
        for x in range(V):
            if M[prev][x] > 0:
                rec(x, seq + [x], p * M[prev][x])
    rec(START, [], 1.0)
    return out


def run_toy(Mp, Mq, gamma, n, L, seed, residual='correct', eos=None):
    tgt = MarkovRunner(torch.tensor(Mp, dtype=torch.float64))
    dft = MarkovRunner(torch.tensor(Mq, dtype=torch.float64))
    gen = torch.Generator().manual_seed(seed)
    counts, agg = {}, dict(rounds=0, proposed=0, examined=0, accepted=0, bonus=0, residual=0, cache_violations=0,
                           full_accept_rounds=0, max_len=0, one_token_rounds=0, truncated_proposals=0)
    eos_ids = () if eos is None else (eos,)
    for _ in range(n):
        r = speculative_generate(tgt, dft, [START], gamma, L, eos_ids, gen, residual=residual)
        counts[tuple(r['tokens'])] = counts.get(tuple(r['tokens']), 0) + 1
        for k in ('rounds', 'proposed', 'examined', 'accepted', 'bonus', 'residual', 'cache_violations',
                  'full_accept_rounds'):
            agg[k] += r['stats'][k]
        agg['max_len'] = max(agg['max_len'], r['n'])
        agg['one_token_rounds'] += sum(1 for ge, k, e in r['per_round'] if ge == 1)
        agg['truncated_proposals'] += sum(1 for ge, k, e in r['per_round'] if ge < gamma)
    return counts, agg


def chi2(counts, joint, n):
    cells = sorted(joint)
    obs = np.array([counts.get(c, 0) for c in cells], float)
    exp = np.array([joint[c] for c in cells]) * n
    unexpected = sum(v for c, v in counts.items() if c not in joint)
    st, p = chisquare(obs, exp)
    return dict(chi2=float(st), df=len(cells) - 1, p_value=float(p), n=n, n_cells=len(cells),
                min_expected=float(exp.min()), impossible_sequences_observed=int(unexpected))


def toy_tests(cfg, out):
    t0 = time.time()
    n, L, a = cfg['toy_n'], cfg['toy_len'], cfg['toy_alpha']
    res = dict(alpha=a, n=n, length=L, MP=MP, MQ=MQ, start=START, tests=[])
    joint = exact_joint(MP, L)
    table = {''.join(map(str, c)): dict(p_target=p) for c, p in sorted(joint.items())}
    for g in cfg['toy_gammas']:
        counts, agg = run_toy(MP, MQ, g, n, L, cfg['toy_seed'] + g)
        c = chi2(counts, joint, n)
        res['tests'].append(dict(name=f'correct_gamma{g}', expect='not rejected', passed=c['p_value'] >= a
                                 and agg['cache_violations'] == 0 and agg['max_len'] <= L, **c, **agg))
        for s, v in table.items():
            v[f'freq_correct_g{g}'] = counts.get(tuple(map(int, s)), 0) / n
    counts, agg = run_toy(MP, MQ, 2, n, L, cfg['toy_seed'] + 100, residual='p')
    c = chi2(counts, joint, n)
    res['tests'].append(dict(name='wrong_residual_p_gamma2', expect='rejected', passed=c['p_value'] < a, **c, **agg))
    for s, v in table.items():
        v['freq_wrong_g2'] = counts.get(tuple(map(int, s)), 0) / n
    # analytic law of the wrong sampler at the first token (illustration): sum min(p,q) * q-accept + (1-...) p
    # forced full acceptance (draft == target): every proposal accepted, bonus token every full round
    m = max(2000, n // 20)
    counts, agg = run_toy(MP, MP, 2, m, L, cfg['toy_seed'] + 200)
    c = chi2(counts, joint, m)
    res['tests'].append(dict(name='forced_accept_draft_eq_target_gamma2', expect='all accepted, bonus used',
                             passed=agg['accepted'] == agg['proposed'] and agg['bonus'] > 0 and c['p_value'] >= a,
                             **c, **agg))
    # forced rejection: draft puts all mass on a symbol the target never emits -> residual = p every round
    Mp0 = [[0.7, 0.3, 0.0], [0.4, 0.6, 0.0], [0.5, 0.5, 0.0]]
    Mq0 = [[0.0, 0.0, 1.0]] * 3
    j0 = exact_joint(Mp0, L)
    counts, agg = run_toy(Mp0, Mq0, 2, m, L, cfg['toy_seed'] + 300)
    c = chi2(counts, j0, m)
    res['tests'].append(dict(name='forced_reject_disjoint_support_gamma2', expect='nothing accepted, law exact',
                             passed=agg['accepted'] == 0 and c['impossible_sequences_observed'] == 0
                             and c['p_value'] >= a, **c, **agg))
    # EOS: 4-symbol chain with an absorbing EOS; sequences stop at EOS or length L
    je = exact_joint(MP_EOS, L, eos=EOS)
    for g in (2, 4):
        counts, agg = run_toy(MP_EOS, MQ_EOS, g, n, L, cfg['toy_seed'] + 400 + g, eos=EOS)
        c = chi2(counts, je, n)
        res['tests'].append(dict(name=f'eos_chain_gamma{g}', expect='not rejected',
                                 passed=c['p_value'] >= a and c['impossible_sequences_observed'] == 0, **c, **agg))
    res['joint_table'] = table
    res['eos_joint'] = {'-'.join(map(str, k)): v for k, v in je.items()}
    res['all_passed'] = all(t['passed'] for t in res['tests'])
    res['seconds'] = time.time() - t0
    jdump(res, out / 'sampler_toy_tests.json')
    print('toy sampler tests:', [(t['name'], round(t['p_value'], 4), t['passed']) for t in res['tests']], flush=True)
    return res


@torch.no_grad()
def real_model_checks(target, draft, tok, prompts, eos_ids, dev, out, gammas=(2, 4), max_new=48, seed=6304):
    """prompts: list of token-id lists (chat-formatted)."""
    rows = dict(split_prefill=[], cache_consistency=[], padding=[], reference=[])
    for which, m in (('target', target), ('draft', draft)):
        for ids in prompts[:3]:
            r = HFRunner(m)
            full = r.reset(ids)
            cut = len(ids) // 2
            r2 = HFRunner(m); r2.reset(ids[:cut])
            part = r2.extend(ids[cut:])[-1]
            r3 = HFRunner(m); r3.reset(ids[:cut]); r3.extend(ids[cut:cut + 3]); r3.crop(cut)   # crop then redo
            redo = r3.extend(ids[cut:])[-1]
            rows['split_prefill'].append(dict(model=which, n=len(ids), cut=cut,
                                              max_abs_prob_diff=float((full - part).abs().max()),
                                              max_abs_prob_diff_after_crop=float((full - redo).abs().max()),
                                              cache_len=r2.length(), expected_len=len(ids)))
    tR, dR = HFRunner(target), HFRunner(draft)
    for g in gammas:
        for i, ids in enumerate(prompts[:3]):
            gen = torch.Generator(device=dev).manual_seed(seed + i)
            res = speculative_generate(tR, dR, ids, g, max_new, eos_ids, gen)
            seq = ids + res['tokens']
            # cache path: the runner state after generation vs a fresh prefill of the returned continuation
            # (an accepted EOS proposal leaves the EOS itself in the target cache; nothing follows it)
            ok_len_t = tR.length() == len(seq) - 1 or (res['reason'] == 'eos' and tR.length() == len(seq))
            tR.crop(len(seq) - 1)
            via_cache = tR.extend([seq[-1]])[-1]
            fresh = HFRunner(target).reset(seq)
            dvia = dR.extend(seq[dR.length():])[-1]
            dfresh = HFRunner(draft).reset(seq)
            rows['cache_consistency'].append(dict(gamma=g, prompt=i, n_out=res['n'], reason=res['reason'],
                                                  cache_violations=res['stats']['cache_violations'],
                                                  target_len_ok=bool(ok_len_t),
                                                  target_max_abs_prob_diff=float((via_cache - fresh).abs().max()),
                                                  draft_max_abs_prob_diff=float((dvia - dfresh).abs().max()),
                                                  **{k: res['stats'][k] for k in ('rounds', 'accepted', 'proposed',
                                                                                  'bonus', 'residual')}))
            gen2 = torch.Generator(device=dev).manual_seed(seed + i)
            ref = target_generate(tR, ids, max_new, eos_ids, gen2)
            rows['reference'].append(dict(gamma=g, prompt=i, spec_n=res['n'], spec_reason=res['reason'],
                                          target_only_n=ref['n'], target_only_reason=ref['reason'],
                                          spec_text=tok.decode(res['tokens']), target_text=tok.decode(ref['tokens'])))
    # left padding: batched first-step logits and greedy continuations vs each prompt alone
    batch = prompts[:4]
    res_b, lb = sample_batch(target, batch, 8, eos_ids, [0] * len(batch), tok.pad_token_id, greedy=True,
                             return_first_logits=True)
    for i, ids in enumerate(batch):
        res_1, l1 = sample_batch(target, [ids], 8, eos_ids, [0], tok.pad_token_id, greedy=True,
                                 return_first_logits=True)
        rows['padding'].append(dict(prompt=i, n=len(ids), max_abs_logit_diff=float((lb[i] - l1[0]).abs().max()),
                                    greedy_tokens_equal=res_b[i]['tokens'] == res_1[0]['tokens']))
    summ = dict(split_prefill_max=max(r['max_abs_prob_diff'] for r in rows['split_prefill']),
                crop_redo_max=max(r['max_abs_prob_diff_after_crop'] for r in rows['split_prefill']),
                cache_target_max=max(r['target_max_abs_prob_diff'] for r in rows['cache_consistency']),
                cache_draft_max=max(r['draft_max_abs_prob_diff'] for r in rows['cache_consistency']),
                cache_violations=sum(r['cache_violations'] for r in rows['cache_consistency']),
                padding_logit_max=max(r['max_abs_logit_diff'] for r in rows['padding']),
                padding_greedy_equal=sum(r['greedy_tokens_equal'] for r in rows['padding']) / len(rows['padding']))
    jdump(dict(summary=summ, **rows), out / 'sampler_real_model_checks.json')
    print('real-model checks:', summ, flush=True)
    return summ
