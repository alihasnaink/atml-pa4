"""Task 3 analysis: tables, figures, paired bootstrap intervals, the speedup cost model, break-even acceptance,
deployment amortisation, qualitative pages and the run manifest. Reads only files written by the stages, so it
can be re-run on a downloaded results folder."""
from __future__ import annotations

import csv, glob, gzip, math, traceback
from pathlib import Path

import numpy as np

from ..common import jdump, read_jsonl
from ..task2.analysis import _csv, _md, _save, _opt, plt
from .config import draft_names, SPEC_BANK, PURE_TARGET_BANK, TRAIN_SEEDS, METHODS, run_name, student_bank

DOMAINS = ['math', 'familiar', 'shifted']


def _mean(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(x)) if x else None


def boot_mean(x, n_boot, seed=6304):
    """Mean and percentile 95% CI over units (prompts)."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(x))


def method_of(d):
    return 'original' if d == 'original' else d.split('_s')[0]


# ---- sampler validation ---------------------------------------------------------------------------------------
def sampler(out, tab, figd):
    V = out / 'validation'
    toy = _opt(V / 'sampler_toy_tests.json')
    res = {}
    if toy:
        cols = ['name', 'expect', 'passed', 'chi2', 'df', 'p_value', 'n', 'min_expected', 'impossible_sequences_observed',
                'proposed', 'examined', 'accepted', 'bonus', 'residual', 'one_token_rounds', 'truncated_proposals',
                'cache_violations', 'max_len']
        _csv(toy['tests'], tab / 'T3_sampler_toy_tests.csv')
        _md(toy['tests'], tab / 'T3_sampler_toy_tests.md', 'Toy Markov chi-square tests (alpha = %g)' % toy['alpha'], cols)
        jt = [dict(sequence=k, **v) for k, v in toy['joint_table'].items()]
        _csv(jt, tab / 'T3_sampler_joint_probs.csv')
        _md(jt, tab / 'T3_sampler_joint_probs.md', 'Exact joint target probability vs empirical sequence frequency')
        res.update(toy_all_passed=toy['all_passed'], toy_tests={t['name']: (t['p_value'], t['passed']) for t in toy['tests']})
        fig, ax = plt.subplots(figsize=(8, 3))
        x = np.arange(len(jt))
        ax.bar(x - 0.2, [r['p_target'] for r in jt], 0.4, label='exact target joint')
        g = sorted(k for k in jt[0] if k.startswith('freq_correct'))[0]
        ax.bar(x + 0.2, [r[g] for r in jt], 0.4, label=f'correct sampler ({g[-2:]})')
        ax.plot(x, [r['freq_wrong_g2'] for r in jt], 'k.', label='wrong sampler (residual := p)')
        ax.set_xticks(x); ax.set_xticklabels([r['sequence'] for r in jt], rotation=90, fontsize=6)
        ax.set_ylabel('probability'); ax.set_xlabel('length-3 sequence'); ax.legend(fontsize=7)
        ax.set_title(f"Toy Markov joint law, n = {toy['n']:,} sequences")
        _save(fig, figd, 'T3_sampler_joint')
    real = _opt(V / 'sampler_real_model_checks.json')
    if real:
        _md([real['summary']], tab / 'T3_sampler_real_checks.md', 'Real-model prefill / cache / padding checks')
        _csv(real['cache_consistency'], tab / 'T3_sampler_cache_consistency.csv')
        res['real_model_checks'] = real['summary']
    mt = _opt(V / 'models_and_tokenizers.json')
    if mt:
        res['tokenizer_agreement_ok'] = mt['tokenizer_agreement']['ok']
        res['generation_configs'] = mt['generation_configs']
    return res


# ---- distillation -----------------------------------------------------------------------------------------------
def distill(out, tab, figd, cfg):
    Dd = out / 'distill'
    pool = _opt(Dd / 'teacher_pool_meta.json', {})
    runs, curves = [], {}
    for s in TRAIN_SEEDS:
        for m in METHODS:
            n = run_name(m, s)
            L = _opt(Dd / f'{n}_log.json')
            if not L:
                runs.append(dict(run=n, status='missing')); continue
            S = L['summary']; curves[n] = L['log']
            merge = _opt(out / 'merge' / f'{n}.json', {})
            sec = S['seconds']
            pool_s = pool.get('seconds', 0.0) if m == 'off' else 0.0
            last = [l['loss'] for l in L['log'][-10:]]
            runs.append(dict(run=n, method=m, seed=s, status='ok', updates=S['updates'], skipped_updates=S['skipped_updates'],
                             presentations=S['presentations'], discarded_rollouts=S['discarded_rollouts'],
                             math_tokens=S['scored_tokens']['math'], short_tokens=S['scored_tokens']['short'],
                             quota_truncated=S['quota_truncated'], eos_frac=S['eos_frac'],
                             mean_len_math=S['mean_response_len']['math'], mean_len_short=S['mean_response_len']['short'],
                             teacher_pool_s=pool_s, student_rollout_s=sec['rollout'], teacher_scoring_s=sec['teacher'],
                             student_fwd_bwd_s=sec['student'], optimizer_s=sec['optim'], run_total_s=sec['total'],
                             merge_s=merge.get('merge_s'), total_cost_s=pool_s + sec['total'] + (merge.get('merge_s') or 0.0),
                             peak_mib=S['peak_mib'], first_loss=L['log'][0]['loss'], final_loss_last10=_mean(last),
                             backbone_params=S['params']['backbone_params'], lora_params=S['params']['lora_params'],
                             merged_max_abs_logit_diff=merge.get('max_abs_logit_diff'),
                             merged_argmax_agreement=merge.get('argmax_agreement')))
    _csv(runs, tab / 'T3_distill_runs.csv')
    _md(runs, tab / 'T3_distill_runs.md', 'Distillation runs (teacher-scored token quotas, updates, costs in seconds)',
        ['run', 'updates', 'skipped_updates', 'presentations', 'math_tokens', 'short_tokens', 'quota_truncated',
         'teacher_pool_s', 'student_rollout_s', 'teacher_scoring_s', 'student_fwd_bwd_s', 'optimizer_s', 'merge_s',
         'total_cost_s', 'peak_mib', 'final_loss_last10'])
    if pool:
        _md([dict(seconds=pool['seconds'], n_responses=pool['n_responses'], math_tokens=pool['tokens']['math'],
                  short_tokens=pool['tokens']['short'], eos_math=pool['eos_frac']['math'], eos_short=pool['eos_frac']['short'],
                  peak_mib=pool['peak_mib'])], tab / 'T3_teacher_pool.md', 'Off-policy teacher-rollout pool')
    if curves:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        for n, log in curves.items():
            m, s = n.split('_s')
            tok = np.array([l['math_tokens'] + l['short_tokens'] for l in log])
            loss = np.array([l['loss'] for l in log])
            k = max(1, len(loss) // 15)
            sm = np.convolve(loss, np.ones(k) / k, mode='valid')
            st = dict(color='C0' if m == 'off' else 'C3', ls='-' if s == str(TRAIN_SEEDS[0]) else '--')
            axes[0].plot(tok, loss, alpha=0.25, **st)
            axes[0].plot(tok[k - 1:], sm, label=n, **st)
            axes[1].plot([l['update'] for l in log], [l['grad_norm'] for l in log], label=n, alpha=0.7, **st)
        axes[0].set_xlabel('teacher-scored response tokens'); axes[0].set_ylabel('KL(p_T || q) per token (nats)')
        axes[0].set_title(f'Distillation loss (moving average over ~{k} updates)'); axes[0].legend(fontsize=7)
        axes[1].set_xlabel('optimizer update'); axes[1].set_ylabel('grad norm (pre-clip)'); axes[1].set_yscale('log')
        _save(fig, figd, 'T3_distill_loss')
    return dict(runs={r['run']: {k: r.get(k) for k in ('updates', 'skipped_updates', 'total_cost_s', 'final_loss_last10')}
                      for r in runs}, pool_s=pool.get('seconds'))


# ---- alignment on common prefixes -------------------------------------------------------------------------
def _read_alignment(out):
    p = out / 'alignment' / 'alignment_positions.csv.gz'
    if not p.exists():
        return []
    with gzip.open(p, 'rt') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ('fkl', 'rkl', 'tv', 'exp_acc', 'target_entropy'):
            r[k] = float(r[k])
        r['agree'] = int(r['agree']); r['position'] = int(r['position'])
    return rows


def _agg(rows):
    n = len(rows)
    return dict(n=n, fkl=_mean([r['fkl'] for r in rows]), rkl=_mean([r['rkl'] for r in rows]),
                tv=_mean([r['tv'] for r in rows]), agree=_mean([r['agree'] for r in rows]),
                exp_acc=_mean([r['exp_acc'] for r in rows]))


def _bin(pos, cfg):
    for lo, hi in cfg['pos_bins']:
        if lo <= pos <= hi:
            return f'{lo}-{hi}'
    lo, hi = cfg['long_bin']
    return f'{lo}-{hi}'


def alignment(out, tab, figd, cfg):
    rows = _read_alignment(out)
    if not rows:
        return {}
    short_hi = cfg['pos_bins'][-1][1]
    banks = sorted({r['bank'] for r in rows}, key=lambda b: (b not in ('teacher', 'original_draft', SPEC_BANK,
                                                                        PURE_TARGET_BANK), b))
    drafts = [d for d in draft_names() if any(r['draft'] == d for r in rows)]
    idx = {}
    for r in rows:
        r['span'] = 'short' if r['position'] <= short_hi else 'long'
        r['bin'] = _bin(r['position'], cfg)
        idx.setdefault((r['bank'], r['draft'], r['span']), []).append(r)
    main = []
    for span in ('short', 'long'):
        for b in banks:
            for d in drafts:
                rr = idx.get((b, d, span), [])
                if rr:
                    main.append(dict(bank=b, span=span, draft=d, method=method_of(d), **_agg(rr)))
    _csv(main, tab / 'T3_alignment_main.csv')
    _md([r for r in main if r['span'] == 'short'], tab / 'T3_alignment_main.md',
        f'Common-prefix alignment, positions 1-{short_hi} (token-weighted means)',
        ['bank', 'draft', 'n', 'fkl', 'rkl', 'tv', 'agree', 'exp_acc'])
    _md([r for r in main if r['span'] == 'long'], tab / 'T3_alignment_long.md',
        'Common-prefix alignment, long response positions %d-%d' % tuple(cfg['long_bin']),
        ['bank', 'draft', 'n', 'fkl', 'rkl', 'tv', 'agree', 'exp_acc'])
    # method level (mean over the two seeds) with seed dispersion
    meth = []
    for span in ('short', 'long'):
        for b in banks:
            for m in ['original'] + METHODS:
                vals = [r for r in main if r['bank'] == b and r['span'] == span and r['method'] == m]
                if not vals:
                    continue
                rec = dict(bank=b, span=span, method=m, n_seeds=len(vals))
                for k in ('fkl', 'rkl', 'tv', 'agree', 'exp_acc'):
                    v = [x[k] for x in vals]
                    rec[k] = float(np.mean(v)); rec[k + '_seed_range'] = float(max(v) - min(v)) if len(v) > 1 else 0.0
                meth.append(rec)
    _csv(meth, tab / 'T3_alignment_methods.csv')
    _md([r for r in meth if r['span'] == 'short'], tab / 'T3_alignment_methods.md',
        'Method-level alignment (mean of training seeds; *_seed_range = max - min over seeds), short positions',
        ['bank', 'method', 'n_seeds', 'fkl', 'fkl_seed_range', 'rkl', 'tv', 'tv_seed_range', 'agree', 'exp_acc',
         'exp_acc_seed_range'])
    # domain x position bin
    grid = {}
    for r in rows:
        grid.setdefault((r['bank'], r['domain'], r['bin'], r['draft']), []).append(r)
    dom = [dict(bank=k[0], domain=k[1], bin=k[2], draft=k[3], **_agg(v)) for k, v in sorted(grid.items())]
    _csv(dom, tab / 'T3_alignment_domain_position.csv')
    dsum = {}
    for r in rows:
        if r['span'] == 'short':
            dsum.setdefault((r['bank'], r['domain'], r['draft']), []).append(r)
    dtab = [dict(bank=k[0], domain=k[1], draft=k[2], **_agg(v)) for k, v in sorted(dsum.items())]
    _csv(dtab, tab / 'T3_alignment_domain.csv')
    _md([r for r in dtab if r['bank'] in ('teacher',) or r['bank'].startswith('student_')], tab / 'T3_alignment_domain.md',
        f'Expected acceptance by workload (positions 1-{short_hi})', ['bank', 'domain', 'draft', 'n', 'fkl', 'tv', 'exp_acc'])
    # paired bootstrap over prompts on the teacher bank (and each own bank): per-prompt mean expected acceptance
    per = {}
    for r in rows:
        if r['span'] == 'short':
            per.setdefault((r['bank'], r['draft'], r['prompt_id']), []).append(r['exp_acc'])
    pm = {k: float(np.mean(v)) for k, v in per.items()}
    boots = []
    comps = [(f'{m}_s{s}', 'original') for s in TRAIN_SEEDS for m in METHODS] + \
            [(f'on_s{s}', f'off_s{s}') for s in TRAIN_SEEDS]
    for b in banks:
        pids = sorted({k[2] for k in pm if k[0] == b})
        for a, c in comps:
            d = [pm[(b, a, p)] - pm[(b, c, p)] for p in pids if (b, a, p) in pm and (b, c, p) in pm]
            if d:
                boots.append(dict(bank=b, comparison=f'{a} - {c}', metric='exp_acc (prompt mean)',
                                  **boot_mean(d, cfg['n_boot'])))
    _csv(boots, tab / 'T3_alignment_bootstrap.csv')
    _md([r for r in boots if r['bank'] in ('teacher', 'original_draft', SPEC_BANK)], tab / 'T3_alignment_bootstrap.md',
        f'Paired bootstrap 95% CI over prompts: difference in expected acceptance (positions 1-{short_hi})')
    # figure: expected acceptance per bank and draft (short positions)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    w = 0.8 / max(1, len(drafts))
    for i, d in enumerate(drafts):
        ys = [next((r['exp_acc'] for r in main if r['bank'] == b and r['draft'] == d and r['span'] == 'short'), np.nan)
              for b in banks]
        ax.bar(np.arange(len(banks)) + i * w, ys, w, label=d)
    ax.set_xticks(np.arange(len(banks)) + 0.4 - w / 2); ax.set_xticklabels(banks, rotation=25, ha='right', fontsize=7)
    ax.set_ylabel('expected acceptance 1 - TV'); ax.set_ylim(0, 1); ax.legend(fontsize=7, ncol=5)
    ax.set_title(f'Common-prefix expected one-token acceptance (positions 1-{short_hi})')
    _save(fig, figd, 'T3_alignment_banks')
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    bins = [f'{lo}-{hi}' for lo, hi in cfg['pos_bins']] + ['%d-%d' % tuple(cfg['long_bin'])]
    for ax, dm in zip(axes, DOMAINS):
        for d in drafts:
            ys = [next((r['exp_acc'] for r in dom if r['bank'] == 'teacher' and r['domain'] == dm and r['bin'] == bn
                        and r['draft'] == d), np.nan) for bn in bins]
            ax.plot(bins, ys, marker='o', label=d)
        ax.set_title(f'teacher bank: {dm}'); ax.set_xlabel('response position')
    axes[0].set_ylabel('expected acceptance'); axes[0].legend(fontsize=6)
    _save(fig, figd, 'T3_alignment_positions')
    return dict(teacher_bank_short={r['draft']: r['exp_acc'] for r in main if r['bank'] == 'teacher' and r['span'] == 'short'})


def consistency(out, tab, figd, cfg):
    """Target-law consistency: supplied teacher bank vs pure target-only bank vs exact speculative bank."""
    p = out / 'alignment' / 'consistency_prompts.csv'
    if not p.exists():
        return {}
    with open(p) as f:
        rows = list(csv.DictReader(f))
    cap = cfg['bank_cap']
    for r in rows:
        for k in ('source_length', 'n_tokens_1_64', 'mean_target_nll_1_64', 'mean_target_entropy_bank_pos'):
            r[k] = float(r[k])
        r['eos'] = float(r['source_length'] < cap)
    al = _read_alignment(out)
    short_hi = cfg['pos_bins'][-1][1]
    ea = {}
    for r in al:
        if r['draft'] == 'original' and r['position'] <= short_hi:
            ea.setdefault((r['bank'], r['prompt_id']), []).append(r['exp_acc'])
    for r in rows:
        v = ea.get((r['bank'], r['prompt_id']))
        r['orig_exp_acc'] = float(np.mean(v)) if v else None
    by = {(r['bank'], r['prompt_id']): r for r in rows}
    banks = ['teacher', PURE_TARGET_BANK, SPEC_BANK, 'original_draft']
    stats = ['source_length', 'eos', 'mean_target_nll_1_64', 'mean_target_entropy_bank_pos', 'orig_exp_acc']
    summ = []
    for b in banks:
        rr = [r for r in rows if r['bank'] == b]
        if rr:
            summ.append(dict(bank=b, n_prompts=len(rr), **{s: _mean([r[s] for r in rr]) for s in stats}))
    tests = []
    for a, c in [(SPEC_BANK, PURE_TARGET_BANK), (SPEC_BANK, 'teacher'), (PURE_TARGET_BANK, 'teacher'),
                 ('original_draft', 'teacher')]:
        pids = sorted({r['prompt_id'] for r in rows if (a, r['prompt_id']) in by and (c, r['prompt_id']) in by})
        for s in stats:
            d = [by[(a, q)][s] - by[(c, q)][s] for q in pids if by[(a, q)][s] is not None and by[(c, q)][s] is not None]
            if d:
                bm = boot_mean(d, cfg['n_boot'])
                tests.append(dict(comparison=f'{a} - {c}', statistic=s, **bm,
                                  ci_excludes_0=bool(bm['lo'] is not None and (bm['lo'] > 0 or bm['hi'] < 0))))
    _csv(summ, tab / 'T3_consistency_banks.csv'); _csv(tests, tab / 'T3_consistency_tests.csv')
    _md(summ, tab / 'T3_consistency_banks.md', 'Prefix-law statistics per bank (per-prompt means)')
    _md(tests, tab / 'T3_consistency_tests.md', 'Paired (by prompt) bootstrap 95% CI of bank differences')
    return dict(spec_vs_pure={t['statistic']: (t['mean'], t['ci_excludes_0']) for t in tests
                              if t['comparison'] == f'{SPEC_BANK} - {PURE_TARGET_BANK}'})


# ---- speculative execution ---------------------------------------------------------------------------------------
def _load_bench(out, tag):
    rows = []
    for p in sorted(glob.glob(str(out / 'bench' / f'{tag}_*.jsonl.gz'))):
        rows += read_jsonl(p)
    for r in rows:
        r['spec_tps'] = r['spec_n'] / r['spec_t_total']; r['tgt_tps'] = r['tgt_n'] / r['tgt_t_total']
        r['ratio'] = r['spec_tps'] / r['tgt_tps']
        r['spec_dec_tps'] = r['spec_n'] / max(r['spec_t_decode'], 1e-12)
        r['tgt_dec_tps'] = r['tgt_n'] / max(r['tgt_t_decode'], 1e-12)
    return rows


def _per_prompt(rows, key):
    """Average a per-row quantity over repetitions -> {prompt_id: value}."""
    d = {}
    for r in rows:
        v = key(r)
        if v is not None:
            d.setdefault(r['prompt_id'], []).append(v)
    return {k: float(np.mean(v)) for k, v in d.items()}


def _cond_summary(rr, n_boot):
    S = lambda k: float(sum(r[k] for r in rr))
    ratio = _per_prompt(rr, lambda r: r['ratio'])
    lr = _per_prompt(rr, lambda r: math.log(r['ratio']))
    bm = boot_mean(list(ratio.values()), n_boot); bl = boot_mean(list(lr.values()), n_boot)
    return dict(n_rows=len(rr), n_prompts=len(ratio),
                acc_per_examined=S('spec_accepted') / max(1, S('spec_examined')),
                acc_per_proposed=S('spec_accepted') / max(1, S('spec_proposed')),
                accepted_per_round=S('spec_accepted') / max(1, S('spec_rounds')),
                tokens_per_round=S('spec_n') / max(1, S('spec_rounds')),
                target_passes_per_token=S('spec_target_passes') / max(1, S('spec_n')),
                draft_passes_per_token=S('spec_draft_passes') / max(1, S('spec_n')),
                spec_tok_s=_mean([r['spec_tps'] for r in rr]), tgt_tok_s=_mean([r['tgt_tps'] for r in rr]),
                ratio_mean=bm['mean'], ratio_lo=bm['lo'], ratio_hi=bm['hi'],
                ratio_geo=math.exp(bl['mean']) if bl['mean'] is not None else None,
                ratio_geo_lo=math.exp(bl['lo']) if bl['lo'] is not None else None,
                ratio_geo_hi=math.exp(bl['hi']) if bl['hi'] is not None else None,
                spec_latency_s=_mean([r['spec_t_total'] for r in rr]), tgt_latency_s=_mean([r['tgt_t_total'] for r in rr]),
                spec_out_tokens=_mean([r['spec_n'] for r in rr]), tgt_out_tokens=_mean([r['tgt_n'] for r in rr]),
                spec_eos=_mean([r['spec_reason'] == 'eos' for r in rr]), tgt_eos=_mean([r['tgt_reason'] == 'eos' for r in rr]),
                spec_truncated=_mean([r['spec_reason'] == 'cap' for r in rr]),
                tgt_truncated=_mean([r['tgt_reason'] == 'cap' for r in rr]),
                spec_peak_mib=max(r['spec_peak_mib'] for r in rr), tgt_peak_mib=max(r['tgt_peak_mib'] for r in rr),
                cache_violations=int(S('spec_cache_violations')))


def break_even_alpha(gamma, c, v):
    """Smallest alpha in [0,1] with 1 + sum_j alpha^j > gamma c + v (None if even alpha = 1 does not pay)."""
    cost = gamma * c + v
    f = lambda a: 1 + sum(a ** j for j in range(1, gamma + 1)) - cost
    if f(1.0) <= 0:
        return None
    if f(0.0) > 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    return hi


def s_hat(alpha, gamma, c, v):
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def spec(out, tab, figd, cfg):
    rows = _load_bench(out, 'primary')
    if not rows:
        return {}
    nb = cfg['n_boot']
    drafts = [d for d in draft_names() if any(r['draft'] == d for r in rows)]
    gammas = sorted({r['gamma'] for r in rows})
    main = []
    for d in drafts:
        for g in gammas:
            rr = [r for r in rows if r['draft'] == d and r['gamma'] == g]
            if rr:
                main.append(dict(draft=d, method=method_of(d), gamma=g, **_cond_summary(rr, nb)))
    _csv(main, tab / 'T3_spec_main.csv')
    _md(main, tab / 'T3_spec_main.md', f'Exact speculative sampling, EOS-aware, cap {cfg["speed_cap"]} '
        '(ratio = per-prompt speculative tok/s / adjacent target-only tok/s; 95% bootstrap CI over prompts)',
        ['draft', 'gamma', 'acc_per_examined', 'acc_per_proposed', 'accepted_per_round', 'target_passes_per_token',
         'draft_passes_per_token', 'spec_tok_s', 'tgt_tok_s', 'ratio_mean', 'ratio_lo', 'ratio_hi', 'ratio_geo',
         'spec_latency_s', 'tgt_latency_s', 'spec_eos', 'spec_truncated', 'spec_peak_mib', 'tgt_peak_mib'])
    # workload and output-length breakdowns
    byd = []
    for d in drafts:
        for g in gammas:
            for dm in DOMAINS:
                rr = [r for r in rows if r['draft'] == d and r['gamma'] == g and r['domain'] == dm]
                if rr:
                    byd.append(dict(draft=d, gamma=g, domain=dm, **_cond_summary(rr, nb)))
    _csv(byd, tab / 'T3_spec_by_domain.csv')
    _md(byd, tab / 'T3_spec_by_domain.md', 'Speculative outcomes by workload',
        ['draft', 'gamma', 'domain', 'n_prompts', 'acc_per_examined', 'accepted_per_round', 'target_passes_per_token',
         'ratio_mean', 'ratio_lo', 'ratio_hi', 'spec_out_tokens', 'spec_eos'])
    byl = []
    for d in drafts:
        for g in gammas:
            for lo, hi in cfg['out_len_bins']:
                rr = [r for r in rows if r['draft'] == d and r['gamma'] == g and lo <= r['spec_n'] <= hi]
                if rr:
                    byl.append(dict(draft=d, gamma=g, out_len=f'{lo}-{hi}', **_cond_summary(rr, nb)))
    _csv(byl, tab / 'T3_spec_by_length.csv')
    _md(byl, tab / 'T3_spec_by_length.md', 'Speculative outcomes by actual output length (speculative run)',
        ['draft', 'gamma', 'out_len', 'n_rows', 'acc_per_examined', 'accepted_per_round', 'target_passes_per_token',
         'ratio_mean', 'spec_eos'])
    # per-round time decomposition
    dec = []
    for d in drafts:
        for g in gammas:
            rr = [r for r in rows if r['draft'] == d and r['gamma'] == g]
            R = sum(r['spec_rounds'] for r in rr)
            parts = {k: sum(r.get(f'spec_t_{k}', 0.0) for r in rr) for k in ('draft', 'verify', 'accept', 'cache', 'host')}
            tot = sum(r['spec_t_total'] for r in rr); pre = sum(r['spec_t_prefill'] for r in rr)
            dec.append(dict(draft=d, gamma=g, rounds=R, **{f'{k}_ms_per_round': 1e3 * v / R for k, v in parts.items()},
                            prefill_ms_per_request=1e3 * pre / len(rr),
                            unaccounted_ms_per_request=1e3 * (tot - pre - sum(parts.values())) / len(rr),
                            **{f'{k}_frac': v / tot for k, v in parts.items()}, prefill_frac=pre / tot,
                            tgt_fwd_ms_per_token=1e3 * sum(r['tgt_t_target_fwd'] for r in rr) / sum(r['tgt_n'] for r in rr),
                            tgt_sample_ms_per_token=1e3 * sum(r['tgt_t_sample'] for r in rr) / sum(r['tgt_n'] for r in rr),
                            tgt_prefill_ms_per_request=1e3 * sum(r['tgt_t_prefill'] for r in rr) / len(rr)))
    _csv(dec, tab / 'T3_round_decomposition.csv')
    _md(dec, tab / 'T3_round_decomposition.md', 'Per-round time decomposition (synchronised timers, ms)',
        ['draft', 'gamma', 'draft_ms_per_round', 'verify_ms_per_round', 'accept_ms_per_round', 'cache_ms_per_round',
         'host_ms_per_round', 'prefill_ms_per_request', 'tgt_fwd_ms_per_token', 'tgt_sample_ms_per_token'])
    # cost model: c, v_gamma (isolated microbenchmarks and in-run), alpha, predicted vs measured speedup
    mb = _opt(out / 'bench' / 'microbench.json', {})
    ref = next((r for r in mb.get('ratios', []) if r['context'] == cfg['micro_ref_length']), None)
    cm = []
    for d in drafts:
        for g in gammas:
            rr = [r for r in rows if r['draft'] == d and r['gamma'] == g]
            m = next(x for x in main if x['draft'] == d and x['gamma'] == g)
            alpha = m['acc_per_examined']
            t_step = sum(r['tgt_t_target_fwd'] for r in rr) / sum(r['tgt_n'] for r in rr)
            c_run = (sum(r['spec_t_draft'] for r in rr) / max(1, sum(r['spec_draft_passes'] for r in rr))) / t_step
            v_run = (sum(r['spec_t_verify'] for r in rr) / sum(r['spec_rounds'] for r in rr)) / t_step
            S_dec = (sum(r['tgt_t_decode'] for r in rr) / sum(r['tgt_n'] for r in rr)) / \
                    (sum(r['spec_t_decode'] for r in rr) / sum(r['spec_n'] for r in rr))
            S_e2e = (sum(r['tgt_t_total'] for r in rr) / sum(r['tgt_n'] for r in rr)) / \
                    (sum(r['spec_t_total'] for r in rr) / sum(r['spec_n'] for r in rr))
            rec = dict(draft=d, gamma=g, alpha=alpha, c_run=c_run, v_run=v_run, S_hat_run=s_hat(alpha, g, c_run, v_run),
                       break_even_alpha_run=break_even_alpha(g, c_run, v_run), S_measured_decode=S_dec,
                       S_measured_e2e=S_e2e)
            if ref:
                c_m = ref.get('c_draft_original'); v_m = ref.get(f'v_{g}')
                rec.update(c_micro=c_m, v_micro=v_m, S_hat_micro=s_hat(alpha, g, c_m, v_m),
                           break_even_alpha_micro=break_even_alpha(g, c_m, v_m))
            cm.append(rec)
    _csv(cm, tab / 'T3_cost_model.csv')
    _md(cm, tab / 'T3_cost_model.md', 'Cost model: alpha = accepted/examined; c, v from isolated microbenchmarks '
        f'(context {cfg["micro_ref_length"]}) and from in-run timers; break-even alpha (None = does not exist)')
    if mb:
        _csv(mb['rows'], tab / 'T3_microbench.csv'); _md(mb['ratios'], tab / 'T3_microbench_ratios.md',
                                                        'Isolated decode costs: c(L) and v_gamma(L)')
    # paired bootstrap: throughput ratio and acceptance / throughput differences between drafts
    boots = []
    for g in gammas:
        def pp(d, f):
            return _per_prompt([r for r in rows if r['draft'] == d and r['gamma'] == g], f)
        acc = lambda r: r['spec_accepted'] / r['spec_examined'] if r['spec_examined'] else None
        for d in drafts:
            boots.append(dict(gamma=g, comparison=f'{d}: spec/target tok/s ratio', **boot_mean(list(pp(d, lambda r: r['ratio']).values()), nb)))
        comps = [(x, 'original') for x in drafts if x != 'original'] + \
                [(f'on_s{s}', f'off_s{s}') for s in TRAIN_SEEDS if f'on_s{s}' in drafts and f'off_s{s}' in drafts]
        for a, c in comps:
            for lab, f in (('acc/examined', acc), ('spec tok/s', lambda r: r['spec_tps']),
                           ('target passes/token', lambda r: r['spec_target_passes'] / r['spec_n'])):
                A, C = pp(a, f), pp(c, f)
                dd = [A[k] - C[k] for k in A if k in C]
                boots.append(dict(gamma=g, comparison=f'{a} - {c}: {lab}', **boot_mean(dd, nb)))
    _csv(boots, tab / 'T3_spec_bootstrap.csv')
    _md(boots, tab / 'T3_spec_bootstrap.md', 'Paired bootstrap 95% CIs over prompts (repetitions averaged per prompt)')
    # figures
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for j, g in enumerate(gammas):
        mm = [m for m in main if m['gamma'] == g]
        x = np.arange(len(mm))
        axes[0].errorbar(x + 0.15 * j, [m['ratio_mean'] for m in mm],
                         yerr=[[m['ratio_mean'] - m['ratio_lo'] for m in mm], [m['ratio_hi'] - m['ratio_mean'] for m in mm]],
                         fmt='o', capsize=3, label=f'gamma={g}')
        axes[1].bar(x + 0.4 * j, [m['acc_per_examined'] for m in mm], 0.4, label=f'gamma={g}')
    for ax in axes:
        ax.set_xticks(np.arange(len(drafts)) + 0.1); ax.set_xticklabels(drafts, rotation=20, fontsize=7)
    axes[0].axhline(1, color='k', lw=0.8); axes[0].set_ylabel('tok/s ratio (spec / target-only)')
    axes[0].set_title('Measured throughput ratio, 95% CI'); axes[0].legend(fontsize=7)
    axes[1].set_ylabel('accepted / examined proposals'); axes[1].set_title('Empirical acceptance'); axes[1].legend(fontsize=7)
    _save(fig, figd, 'T3_spec_main')
    fig, ax = plt.subplots(figsize=(9, 3.2))
    labs = [f"{x['draft']}\ng{x['gamma']}" for x in dec]
    bottom = np.zeros(len(dec))
    for k in ('draft', 'verify', 'accept', 'cache', 'host'):
        v = np.array([x[f'{k}_ms_per_round'] for x in dec]); ax.bar(labs, v, bottom=bottom, label=k); bottom += v
    ax.set_ylabel('ms per speculative round'); ax.legend(fontsize=7); ax.tick_params(axis='x', labelsize=6)
    ax.set_title('Per-round time decomposition')
    _save(fig, figd, 'T3_round_decomposition')
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for x in cm:
        ax.scatter(x['S_hat_run'], x['S_measured_e2e'], marker='o' if x['gamma'] == gammas[0] else 's')
        ax.annotate(f"{x['draft']} g{x['gamma']}", (x['S_hat_run'], x['S_measured_e2e']), fontsize=5)
    lim = [0, max(1.2, max(max(x['S_hat_run'], x['S_measured_e2e']) for x in cm) * 1.1)]
    ax.plot(lim, lim, 'k--', lw=0.8); ax.set_xlabel('predicted S_hat (in-run c, v; alpha)'); ax.set_ylabel('measured S (e2e)')
    ax.set_title('Predicted vs measured speedup'); _save(fig, figd, 'T3_cost_model')
    return dict(main={f"{m['draft']}_g{m['gamma']}": dict(acc=m['acc_per_examined'], ratio=m['ratio_mean'],
                                                          ci=(m['ratio_lo'], m['ratio_hi'])) for m in main},
                cache_violations=sum(m['cache_violations'] for m in main))


def fixed64_and_adapter(out, tab, figd, cfg):
    res = {}
    rows = _load_bench(out, 'fixed64')
    if rows:
        t = []
        for d in draft_names():
            for g in sorted({r['gamma'] for r in rows}):
                rr = [r for r in rows if r['draft'] == d and r['gamma'] == g]
                if rr:
                    t.append(dict(draft=d, gamma=g, **_cond_summary(rr, cfg['n_boot'])))
        _csv(t, tab / 'T3_fixed64.csv')
        _md(t, tab / 'T3_fixed64.md', 'Fixed-64-token throughput diagnostic (EOS ignored for timing only, math prompts)',
            ['draft', 'gamma', 'n_prompts', 'acc_per_examined', 'accepted_per_round', 'spec_tok_s', 'tgt_tok_s',
             'ratio_mean', 'ratio_lo', 'ratio_hi'])
        res['fixed64'] = {f"{x['draft']}_g{x['gamma']}": x['ratio_mean'] for x in t}
    ad = _load_bench(out, 'adapter')
    if ad:
        t = []
        for d in sorted({r['draft'] for r in ad}):
            rr = [r for r in ad if r['draft'] == d]
            t.append(dict(variant=d, draft_ms_per_pass=1e3 * sum(r['spec_t_draft'] for r in rr) / sum(r['spec_draft_passes'] for r in rr),
                          **_cond_summary(rr, cfg['n_boot'])))
        mb = _opt(out / 'bench' / 'microbench.json', {})
        for x in t:
            lab = 'draft_' + ('unmerged_' if x['variant'].endswith('_unmerged') else 'merged_') + x['variant'].rsplit('_', 1)[0]
            m = next((r for r in mb.get('rows', []) if r['model'] == lab and r['context'] == cfg['micro_ref_length']
                      and r['n_tokens'] == 1), None)
            x['micro_step_ms'] = 1e3 * m['median_s'] if m else None
        merge = [_opt(p) for p in sorted(glob.glob(str(out / 'merge' / '*.json')))]
        _md(t, tab / 'T3_adapter_overhead.md', 'Merged vs unmerged adapter (same prompts and seeds)',
            ['variant', 'n_prompts', 'draft_ms_per_pass', 'micro_step_ms', 'acc_per_examined', 'spec_tok_s', 'ratio_mean'])
        _md(merge, tab / 'T3_merge_check.md', 'Merged FP16 vs unmerged (FP16 backbone + FP32 adapters) logits')
        res['adapter'] = {x['variant']: x['draft_ms_per_pass'] for x in t}
    return res


def expected_vs_empirical(out, tab, figd, cfg):
    al = _read_alignment(out); rows = _load_bench(out, 'primary')
    if not al or not rows:
        return {}
    short_hi = cfg['pos_bins'][-1][1]
    ex = {}
    for r in al:
        if r['position'] <= short_hi:
            ex.setdefault((r['bank'], r['draft'], r['domain']), []).append(r['exp_acc'])
            ex.setdefault((r['bank'], r['draft'], 'all'), []).append(r['exp_acc'])
    out_rows = []
    for d in draft_names():
        own = 'original_draft' if d == 'original' else student_bank(d)
        for dm in DOMAINS + ['all']:
            for g in sorted({r['gamma'] for r in rows}):
                rr = [r for r in rows if r['draft'] == d and r['gamma'] == g and (dm == 'all' or r['domain'] == dm)]
                if not rr:
                    continue
                emp = sum(r['spec_accepted'] for r in rr) / max(1, sum(r['spec_examined'] for r in rr))
                rec = dict(draft=d, domain=dm, gamma=g, empirical_acc=emp)
                for b, lab in (('teacher', 'exp_teacher_bank'), (PURE_TARGET_BANK, 'exp_target_pure_bank'),
                               (SPEC_BANK, 'exp_spec_bank'), (own, 'exp_own_bank')):
                    v = ex.get((b, d, dm))
                    rec[lab] = float(np.mean(v)) if v else None
                out_rows.append(rec)
    _csv(out_rows, tab / 'T3_expected_vs_empirical.csv')
    _md(out_rows, tab / 'T3_expected_vs_empirical.md', 'Expected one-token acceptance on common banks vs empirical '
        'acceptance along speculative trajectories')
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for r in out_rows:
        if r['domain'] != 'all' and r['exp_target_pure_bank'] is not None:
            ax.scatter(r['exp_target_pure_bank'], r['empirical_acc'], marker='o' if r['gamma'] == 2 else 's',
                       color={'math': 'C0', 'familiar': 'C1', 'shifted': 'C2'}[r['domain']], s=14)
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8); ax.set_xlabel('expected acceptance, pure-target bank')
    ax.set_ylabel('empirical accepted / examined'); ax.set_title('Expected vs empirical (o: g=2, s: g=4)')
    _save(fig, figd, 'T3_expected_vs_empirical')
    return {}


def quality(out, tab, figd, cfg):
    rows = []
    for p in sorted(glob.glob(str(out / 'quality' / 'quality_*.jsonl.gz'))):
        rows += read_jsonl(p)
    if not rows:
        return {}
    t = []
    for m in ['target'] + draft_names():
        for dm in DOMAINS:
            rr = [r for r in rows if r['model'] == m and r['domain'] == dm]
            if not rr:
                continue
            rec = dict(model=m, domain=dm, n=len(rr), accuracy=_mean([r['correct'] for r in rr]),
                       truncated=_mean([r['truncated'] for r in rr]), mean_tokens=_mean([r['n'] for r in rr]))
            if dm == 'math':
                rec['unextractable'] = _mean([not r['extractable'] for r in rr])
                rec['acc_untruncated'] = _mean([r['correct'] for r in rr if not r['truncated']])
            else:
                rec['compliant'] = _mean([r['compliant'] for r in rr]); rec['contains_answer'] = _mean([r['contains_answer'] for r in rr])
            t.append(rec)
    _csv(t, tab / 'T3_standalone_quality.csv')
    _md(t, tab / 'T3_standalone_quality.md', f'Standalone answer quality (temperature 1, caps {cfg["quality_cap_math"]}/'
        f'{cfg["quality_cap_short"]}, {cfg["quality_reps"]} sampled repetitions; measures each model alone)',
        ['model', 'domain', 'n', 'accuracy', 'truncated', 'unextractable', 'acc_untruncated', 'compliant',
         'contains_answer', 'mean_tokens'])
    return {f"{r['model']}_{r['domain']}": r['accuracy'] for r in t}


def deployment(out, tab, figd, cfg):
    rows = _load_bench(out, 'primary')
    runs = {r['run']: r for r in (_csv_read(out / 'tables' / 'T3_distill_runs.csv') or []) if r.get('status') == 'ok'}
    if not rows:
        return {}
    t = []
    for d in draft_names():
        for g in sorted({r['gamma'] for r in rows}):
            rr = [r for r in rows if r['draft'] == d and r['gamma'] == g]
            if not rr:
                continue
            save_vs_target = _mean([r['tgt_t_total'] - r['spec_t_total'] for r in rr])
            orig = {(r['prompt_id'], r['rep']): r for r in rows if r['draft'] == 'original' and r['gamma'] == g}
            dd = [orig[(r['prompt_id'], r['rep'])]['spec_t_total'] - r['spec_t_total'] for r in rr
                  if (r['prompt_id'], r['rep']) in orig]
            save_vs_orig = _mean(dd) if d != 'original' else 0.0
            cost = float(runs[d]['total_cost_s']) if d in runs else (0.0 if d == 'original' else None)
            be = lambda s: (cost / s if (cost is not None and s and s > 0) else None)
            t.append(dict(draft=d, gamma=g, training_cost_s=cost, saving_vs_target_s_per_request=save_vs_target,
                          saving_vs_original_draft_s_per_request=save_vs_orig,
                          break_even_requests_vs_target=be(save_vs_target) if d != 'original' else 0.0,
                          break_even_requests_vs_original=be(save_vs_orig) if d != 'original' else None))
    _csv(t, tab / 'T3_deployment.csv')
    _md(t, tab / 'T3_deployment.md', 'Deployment amortisation: measured per-request saving (64-token cap, EOS-aware) '
        'and requests needed to repay distillation + merging (None = never at the measured saving)')
    return {f"{x['draft']}_g{x['gamma']}": x['break_even_requests_vs_target'] for x in t}


def _csv_read(p):
    p = Path(p)
    if not p.exists():
        return None
    with open(p) as f:
        return list(csv.DictReader(f))


def qualitative(out, tab, cfg):
    """Selection rule: the first prompt (by id) of each workload; target-only and speculative continuations from
    the primary benchmark (repetition 0, gamma 4) and each model's standalone answer (repetition 0)."""
    rows = _load_bench(out, 'primary')
    qrows = []
    for p in sorted(glob.glob(str(out / 'quality' / 'quality_*.jsonl.gz'))):
        qrows += read_jsonl(p)
    if not rows:
        return
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg['draft_id'])
        dec = lambda ids: tok.decode(ids, skip_special_tokens=False)
    except Exception:
        dec = lambda ids: str(ids)
    qd = out / 'qualitative'; qd.mkdir(exist_ok=True)
    g = max(r['gamma'] for r in rows)
    lines = ['# Matched-prompt continuations', '',
             'Selection rule (fixed before inspection): first prompt id of each workload. Speculative outputs follow '
             'the target distribution, so differences between drafts are sampling differences, not quality differences. '
             f'Benchmark rows: repetition 0, gamma {g}, cap {cfg["speed_cap"]}. Standalone rows: repetition 0, '
             'answer-quality caps.', '']
    for dm in DOMAINS:
        pids = sorted({r['prompt_id'] for r in rows if r['domain'] == dm})
        if not pids:
            continue
        pid = pids[0]
        lines += [f'## {dm}: {pid}', '']
        for r in sorted(rows, key=lambda r: draft_names().index(r['draft']) if r['draft'] in draft_names() else 99):
            if r['prompt_id'] == pid and r['rep'] == 0 and r['gamma'] == g:
                lines += [f"**{r['draft']} (speculative; accepted {r['spec_accepted']}/{r['spec_examined']} examined, "
                          f"{r['spec_target_passes']} target passes, {r['spec_n']} tokens, {r['spec_reason']})**", '',
                          '```', dec(r['spec_tokens']), '```', '']
        for q in qrows:
            if q['prompt_id'] == pid and q['rep'] == 0:
                lines += [f"**{q['model']} standalone (correct={q['correct']}, truncated={q['truncated']})**", '',
                          '```', q['text'][:1500], '```', '']
    (qd / 'README.md').write_text('\n'.join(lines))
    ex = _opt(out / 'alignment' / 'disagreement_examples.json')
    if ex:
        L = ['# Aligned prefix-level disagreements (teacher bank)', '',
             'Selection rule: first prompts (by id) of each workload; the first saved position where the original '
             "draft's argmax differs from the target's argmax. Same prefix for every draft.", '']
        for e in ex:
            L += [f"## {e['prompt_id']} ({e['domain']}), position {e['position']}", '', f"prefix tail: `{e['prefix_tail']!r}`",
                  '', f"target top-3: {e['target_top3']}", '']
            for d in draft_names():
                if d in e:
                    L.append(f"- {d}: top-3 {e[d]['top3']}, q(target argmax) = {e[d]['q_of_target_argmax']:.3f}, "
                             f"TV = {e[d]['tv']:.3f}")
            L.append('')
        (qd / 'disagreements.md').write_text('\n'.join(L))


def run_all(out, cfg, total_s=None, extra=None):
    out = Path(out); tab = out / 'tables'; figd = out / 'figures'
    tab.mkdir(parents=True, exist_ok=True); figd.mkdir(parents=True, exist_ok=True)
    man = dict(mode=cfg['mode'], total_s=total_s, **(extra or {}))
    errors = {}
    for name, fn in [('sampler', lambda: sampler(out, tab, figd)), ('distill', lambda: distill(out, tab, figd, cfg)),
                     ('alignment', lambda: alignment(out, tab, figd, cfg)),
                     ('consistency', lambda: consistency(out, tab, figd, cfg)),
                     ('spec', lambda: spec(out, tab, figd, cfg)),
                     ('fixed64_adapter', lambda: fixed64_and_adapter(out, tab, figd, cfg)),
                     ('expected_vs_empirical', lambda: expected_vs_empirical(out, tab, figd, cfg)),
                     ('quality', lambda: quality(out, tab, figd, cfg)),
                     ('deployment', lambda: deployment(out, tab, figd, cfg)),
                     ('qualitative', lambda: qualitative(out, tab, cfg))]:
        try:
            man[name] = fn() or {}
        except Exception:
            errors[name] = traceback.format_exc(); print(errors[name])
    man['analysis_errors'] = errors
    man['banks'] = _opt(out / 'banks' / 'banks_manifest.json')
    jdump(man, out / 'run_manifest.json')
    return man
