"""Task 2 analysis: tables, figures, paired bootstrap intervals, qualitative pages and the run manifest.
Reads only files written by Parts A-C, so it can be re-run on a downloaded results folder."""
from __future__ import annotations

import csv, json, traceback
from pathlib import Path

import numpy as np

from ..common import jdump, jload

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'figure.dpi': 130, 'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3})


def _opt(p, default=None):
    p = Path(p)
    return jload(p) if p.exists() else default


def _csv(rows, path):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def _md(rows, path, title=None, cols=None):
    if not rows:
        Path(path).write_text((f'## {title}\n\n' if title else '') + '(no rows)\n'); return
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    fmt = lambda v: f'{v:.4g}' if isinstance(v, float) else ('' if v is None else str(v))
    lines = ([f'## {title}', ''] if title else []) + ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(fmt(r.get(c)) for c in cols) + ' |' for r in rows]
    Path(path).write_text('\n'.join(lines) + '\n')


def _save(fig, d, name):
    fig.tight_layout(); fig.savefig(d / f'{name}.png'); fig.savefig(d / f'{name}.pdf'); plt.close(fig)


# ---- Part A ------------------------------------------------------------------------------------------------------
def part_a(out, tab, figd):
    A = out / 'part_a'
    corr = _opt(A / 'correctness.json', []); bench = _opt(A / 'benchmark.json', [])
    rows = []
    for r in corr:
        row = dict(L=r['L'], dtype=r['dtype'], impl=r['impl'], status=r['status'], reason=r.get('reason'))
        if r['status'] == 'ok':
            for t in ('out', 'dq', 'dk', 'dv'):
                row[f'{t}_max_abs'] = r[t]['max_abs']; row[f'{t}_rel_fro'] = r[t]['rel_fro']
        rows.append(row)
    _csv(rows, tab / 'A_errors.csv')
    _md([r for r in rows if r['status'] == 'ok'], tab / 'A_errors.md', 'A1-A3 output/gradient error vs dense FP32 reference',
        ['L', 'dtype', 'impl', 'out_max_abs', 'out_rel_fro', 'dq_max_abs', 'dk_max_abs', 'dv_max_abs'])
    brows = []
    for r in bench:
        brows.append(dict(L=r['L'], dtype=r['dtype'], impl=r['impl'], status=r['status'], reason=r.get('reason'),
                          sdpa_dispatched=r.get('sdpa_dispatched'),
                          fwd_ms=r.get('fwd', {}).get('mean_ms'), fwd_std=r.get('fwd', {}).get('std_ms'),
                          fwdbwd_ms=r.get('fwdbwd', {}).get('mean_ms'), fwdbwd_std=r.get('fwdbwd', {}).get('std_ms'),
                          fwd_peak_alloc_MiB=r.get('fwd_peak_alloc_MiB'), fwdbwd_peak_alloc_MiB=r.get('fwdbwd_peak_alloc_MiB'),
                          fwdbwd_peak_reserved_MiB=r.get('fwdbwd_peak_reserved_MiB')))
    _csv(brows, tab / 'A_benchmark.csv')
    _md(brows, tab / 'A_benchmark.md', 'A2/A3 latency (mean of reps, ms) and peak allocated memory above inputs (MiB)',
        ['L', 'dtype', 'impl', 'status', 'fwd_ms', 'fwdbwd_ms', 'fwd_peak_alloc_MiB', 'fwdbwd_peak_alloc_MiB', 'reason'])
    # backend / unsupported table
    be = {}
    for r in bench:
        key = (r['dtype'], r['L'])
        be.setdefault(key, dict(dtype=r['dtype'], L=r['L']))
        if r['impl'] == 'sdpa_default':
            be[key]['dispatched'] = r.get('sdpa_dispatched')
        if r['impl'].startswith('sdpa_') or r['impl'] in ('dense', 'tiled_autograd', 'tiled_recompute'):
            be[key][r['impl']] = r['status']
    _md(list(be.values()), tab / 'A_backends.md', 'Backend availability by dtype and length (ok / unsupported / oom / skipped)')
    for name in ('tile_sweep', 'causality', 'edge_cases'):
        d = _opt(A / f'{name}.json', [])
        flat = []
        for r in d:
            f = {}
            for k, v in r.items():
                if isinstance(v, dict):
                    f.update({f'{k}_{kk}': vv for kk, vv in v.items()})
                else:
                    f[k] = v
            flat.append(f)
        _csv(flat, tab / f'A_{name}.csv'); _md(flat, tab / f'A_{name}.md', f'A {name}')
    # figures
    ok = [r for r in bench if r['status'] == 'ok']
    impls = sorted({r['impl'] for r in ok}); dts = sorted({r['dtype'] for r in ok})
    for metric, lab, fname in [('fwd', 'forward latency (ms)', 'A_latency_forward'),
                               ('fwdbwd', 'forward+backward latency (ms)', 'A_latency_fwd_bwd'),
                               ('fwdbwd_peak_alloc_MiB', 'peak allocated above inputs, fwd+bwd (MiB)', 'A_memory_fwd_bwd'),
                               ('fwd_peak_alloc_MiB', 'peak allocated above inputs, forward (MiB)', 'A_memory_forward')]:
        if not dts:
            break
        fig, ax = plt.subplots(1, len(dts), figsize=(5.2 * len(dts), 3.6), squeeze=False)
        for a, dt in zip(ax[0], dts):
            for im in impls:
                pts = sorted((r['L'], r[metric]['mean_ms'] if isinstance(r.get(metric), dict) else r.get(metric))
                             for r in ok if r['dtype'] == dt and r['impl'] == im)
                pts = [p for p in pts if p[1] is not None]
                if pts:
                    a.plot(*zip(*pts), 'o-', label=im, ms=3)
            a.set_xscale('log', base=2); a.set_yscale('log'); a.set_xlabel('sequence length L'); a.set_ylabel(lab)
            a.set_title(f'{dt}, B=2, H=4, d=64')
        ax[0][0].legend(fontsize=6); _save(fig, figd, fname)
    okc = [r for r in corr if r['status'] == 'ok']
    if okc:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for a, t in zip(ax, ('out', 'dq')):
            for dt in sorted({r['dtype'] for r in okc}):
                for im in sorted({r['impl'] for r in okc}):
                    pts = sorted((r['L'], r[t]['rel_fro']) for r in okc if r['dtype'] == dt and r['impl'] == im and r[t]['finite'])
                    if pts:
                        a.plot(*zip(*pts), 'o-' if dt == 'float32' else 's--', ms=3, label=f'{im} {dt}')
            a.set_xscale('log', base=2); a.set_yscale('log'); a.set_xlabel('L')
            a.set_ylabel(f'relative Frobenius error ({"output" if t == "out" else "dQ"})')
        ax[0].legend(fontsize=5); _save(fig, figd, 'A_errors_vs_length')


# ---- Part B ------------------------------------------------------------------------------------------------------
def load_runs(out):
    runs = []
    for p in sorted((out / 'part_b' / 'runs').glob('*.json')):
        r = jload(p)
        if r.get('status') == 'ok':
            runs.append(r)
    return runs


def part_b(out, tab, figd, cfg):
    B = out / 'part_b'
    runs = load_runs(out)
    if not runs:
        return {}
    names = list(dict.fromkeys(r['name'] for r in runs))
    long = []
    for r in runs:
        for cell, v in r['test'].items():
            long.append(dict(model=r['name'], seed=r['seed'], eval_cell=cell, acc=v['acc'], control='none'))
        for lab, summ in r.get('test_time_controls', {}).items():
            for cell, v in summ.items():
                long.append(dict(model=r['name'], seed=r['seed'], eval_cell=cell, acc=v['acc'], control=f'test_{lab}'))
    _csv(long, tab / 'B_accuracy_long.csv')
    summ = []
    for n in names:
        rs = [r for r in runs if r['name'] == n]
        for k in (4, 8, 16):
            row = dict(model=n, eval_K=k, seeds=len(rs), params=rs[0]['params'])
            for reg in ('near', 'far', 'mixed'):
                a = [r['test'][f'K{k}_{reg}']['acc'] for r in rs if f'K{k}_{reg}' in r['test']]
                row[reg] = float(np.mean(a)) if a else None; row[f'{reg}_sd'] = float(np.std(a)) if a else None
            summ.append(row)
    _csv(summ, tab / 'B_accuracy_by_K.csv')
    trained_k = [r for r in summ if f'_K{r["eval_K"]}_' in r['model']]
    _md(trained_k, tab / 'B_accuracy_trainedK.md',
        'MQAR test accuracy at the trained K (mean over seeds; chance 1/64, random-choice 1/K)',
        ['model', 'eval_K', 'seeds', 'near', 'near_sd', 'far', 'far_sd', 'mixed', 'mixed_sd', 'params'])
    # distance-by-load (pooled over regimes, weighted by query counts)
    bins = cfg['b_dist_bins']; bl = [f'bin_{a}_{b}' for a, b in zip(bins[:-1], bins[1:])]
    heat = {}
    for n in names:
        rs = [r for r in runs if r['name'] == n]
        M = np.full((3, len(bl)), np.nan)
        for i, k in enumerate((4, 8, 16)):
            for j, b in enumerate(bl):
                num = den = 0
                for r in rs:
                    for reg in ('near', 'far', 'mixed'):
                        c = r['test'].get(f'K{k}_{reg}', {}).get(b)
                        if c and c['acc'] is not None:
                            num += c['acc'] * c['n']; den += c['n']
                M[i, j] = num / den if den else np.nan
        heat[n] = M
    jdump({n: m.tolist() for n, m in heat.items()}, tab / 'B_distance_by_load.json')
    cols = 4; rows_ = int(np.ceil(len(names) / cols))
    fig, ax = plt.subplots(rows_, cols, figsize=(3.1 * cols, 2.3 * rows_), squeeze=False)
    for a, n in zip(ax.ravel(), names):
        im = a.imshow(heat[n], vmin=0, vmax=1, cmap='viridis', aspect='auto')
        a.set_xticks(range(len(bl))); a.set_xticklabels([f'[{x},{y})' for x, y in zip(bins[:-1], bins[1:])], fontsize=6)
        a.set_yticks(range(3)); a.set_yticklabels(['K=4', 'K=8', 'K=16'], fontsize=6)
        a.set_title(f'{n} (trained K={n.split("_K")[1].split("_")[0]})', fontsize=7); a.grid(False)
        for i in range(3):
            for j in range(len(bl)):
                if np.isfinite(heat[n][i, j]):
                    a.text(j, i, f'{heat[n][i, j]:.2f}', ha='center', va='center', fontsize=5,
                           color='w' if heat[n][i, j] < 0.5 else 'k')
    for a in ax.ravel()[len(names):]:
        a.axis('off')
    fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.6, label='accuracy'); fig.savefig(figd / 'B_distance_by_load.png')
    fig.savefig(figd / 'B_distance_by_load.pdf'); plt.close(fig)
    # train-vs-test mask controls
    ctrl = []
    for n in names:
        if not n.startswith('dense'):
            continue
        k = int(n.split('_K')[1].split('_')[0])
        rs = [r for r in runs if r['name'] == n]
        for lab in ['none'] + [f'test_{x}' for x in ['window'] + [f'top{t}' for t in cfg['b_topk']]]:
            row = dict(model=n, control=lab, eval_K=k)
            for reg in ('near', 'far', 'mixed'):
                vals = [(r['test'] if lab == 'none' else r['test_time_controls'][lab[5:]])[f'K{k}_{reg}']['acc'] for r in rs]
                row[reg] = float(np.mean(vals))
            ctrl.append(row)
    for n in names:
        if n.startswith('window'):
            k = int(n.split('_K')[1].split('_')[0]); rs = [r for r in runs if r['name'] == n]
            ctrl.append(dict(model=n, control='trained with W=64', eval_K=k,
                             **{reg: float(np.mean([r['test'][f'K{k}_{reg}']['acc'] for r in rs])) for reg in ('near', 'far', 'mixed')}))
    _md(ctrl, tab / 'B_mask_controls.md', 'Train-time vs test-time-only restrictions (mean over seeds)')
    # learning curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    cmap = plt.get_cmap('tab20')
    for i, n in enumerate(names):
        rs = [r for r in runs if r['name'] == n]
        for j, r in enumerate(rs):
            u = [c['update'] for c in r['curve']]; l = [c['train_loss'] for c in r['curve']]
            ax[0].plot(u, l, color=cmap(i % 20), lw=0.8, alpha=0.8, label=n if j == 0 else None)
            own = f'K{r["K"]}_{r["train_regime"]}'
            ax[1].plot([c['update'] for c in r['dev_curve']], [c.get(own) for c in r['dev_curve']], 'o-', ms=2,
                       color=cmap(i % 20), lw=0.8, alpha=0.8, label=n if j == 0 else None)
    ax[0].set_xlabel('update'); ax[0].set_ylabel('training loss (query CE)'); ax[0].set_yscale('log')
    ax[1].set_xlabel('update'); ax[1].set_ylabel('development accuracy (trained K, regime)')
    ax[1].legend(fontsize=5, ncol=2); _save(fig, figd, 'B_learning_curves')
    # resources
    theo = _opt(B / 'theoretical_costs.json', {}); sweep = _opt(B / 'inference_sweep.json', [])
    res = []
    for arch in ('dense', 'window', 'localdil', 'linear', 'delta'):
        rs = [r for r in runs if r['arch'] == arch]
        if not rs:
            continue
        res.append(dict(arch=arch, params=rs[0]['params'], s_per_update=float(np.mean([r['s_per_update'] for r in rs])),
                        peak_train_alloc_MiB=float(np.mean([r['peak_train_alloc_MiB'] or np.nan for r in rs])),
                        theoretical=json.dumps(theo.get(arch, {}))))
    _md(res, tab / 'B_resources.md', 'Measured training cost (T=256, batch 32) and theoretical costs at T=256')
    _csv(sweep, tab / 'B_inference_sweep.csv')
    _md(sweep, tab / 'B_inference_sweep.md', 'Forward-only inference sweep (random embeddings, B=2, H=4, d=128)',
        ['T', 'arch', 'impl', 'status', 'mean_ms', 'peak_alloc_above_inputs_MiB', 'materialised_mask_or_score_bytes'])
    oks = [r for r in sweep if r.get('status') == 'ok']
    if oks:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for key in dict.fromkeys((r['arch'], r['impl']) for r in oks):
            pts = sorted((r['T'], r['mean_ms'], r.get('peak_alloc_above_inputs_MiB')) for r in oks if (r['arch'], r['impl']) == key)
            ax[0].plot([p[0] for p in pts], [p[1] for p in pts], 'o-', ms=3, label=f'{key[0]}: {key[1][:28]}')
            if pts[0][2] is not None:
                ax[1].plot([p[0] for p in pts], [p[2] for p in pts], 'o-', ms=3)
        for a, lab in zip(ax, ('forward latency (ms)', 'peak allocated above inputs (MiB)')):
            a.set_xscale('log', base=2); a.set_yscale('log'); a.set_xlabel('T'); a.set_ylabel(lab)
        ax[0].legend(fontsize=5); _save(fig, figd, 'B_inference_sweep')
    # B3
    b3 = []
    for n in ('dense_K16_mixed', 'linear_K16_mixed', 'delta_K16_mixed', 'localdil_K16_mixed', 'window_K16_mixed'):
        for r in [r for r in runs if r['name'] == n]:
            b3.append(dict(model=n, seed=r['seed'], params=r['params'], **{reg: r['test'][f'K16_{reg}']['acc'] for reg in ('near', 'far', 'mixed')}))
    _md(b3, tab / 'B3_intervention.md', 'B3: delta-rule intervention vs comparators at K=16, per seed')
    return dict(n_runs=len(runs), failed=[p.stem for p in (B / 'runs').glob('*.json') if jload(p).get('status') != 'ok'])


# ---- Part C ------------------------------------------------------------------------------------------------------
def load_cases(out):
    p = out / 'part_c' / 'cases.jsonl'
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def paired_bootstrap(a, b, n_boot, seed):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b; rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(1)
    return dict(diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                n=int(len(d)), n_boot=n_boot)


def part_c(out, tab, figd, cfg):
    from .kvcache import METHODS, COMPRESSED
    cases = load_cases(out)
    if not cases:
        return {}
    C = out / 'part_c'
    M = lambda m, k: [c['methods'][m].get(k) for c in cases]
    ref_ok = np.array(M('fp16', 'correct'), bool)
    main = []
    for m in METHODS:
        corr = np.array(M(m, 'correct'), bool)
        nn = lambda k: (float(np.nanmean([x for x in M(m, k) if x is not None])) if any(x is not None for x in M(m, k)) else None)
        main.append(dict(method=m, n=len(cases), accuracy=float(corr.mean()),
                         acc_given_fp16_correct=float(corr[ref_ok].mean()) if ref_ok.any() else None,
                         answer_nll=nn('answer_nll'), kl_post_prefill=nn('kl_post_prefill'),
                         kl_teacher_forced=nn('kl_teacher_forced_mean'), evidence_retained=nn('evidence_retained_frac'),
                         code_retained=nn('code_retained_frac'), fraction_of_fp16_bytes=nn('fraction_of_fp16'),
                         max_bytes_over_budget=max(c['methods'][m]['realized_bytes'] / c['budget_bytes'] for c in cases),
                         all_within_budget=all(c['methods'][m].get('within_budget') in (True, None) for c in cases),
                         scoring_s=nn('scoring_s'), compress_s=nn('compress_s'), suffix_forward_s=nn('suffix_forward_s'),
                         decode_ms_per_token=nn('decode_ms_per_token'), peak_alloc_MiB=nn('peak_alloc_MiB'),
                         realized_MB=nn('realized_bytes') / 1e6, live_end_MB=nn('live_cache_bytes_end') / 1e6,
                         dequantized_working_MB=nn('dequantized_fp16_working_bytes') / 1e6))
    _csv(main, tab / 'C_matched_budget.csv')
    _md(main, tab / 'C_matched_budget.md', 'C5: matched INT4-budget comparison (all prompts; budget = INT4 channel-K/token-V bytes)',
        ['method', 'n', 'accuracy', 'acc_given_fp16_correct', 'answer_nll', 'kl_post_prefill', 'kl_teacher_forced',
         'evidence_retained', 'code_retained', 'fraction_of_fp16_bytes', 'max_bytes_over_budget'])
    _md(main, tab / 'C_systems_per_prompt.md', 'C5: per-prompt systems costs (means)',
        ['method', 'scoring_s', 'compress_s', 'suffix_forward_s', 'decode_ms_per_token', 'peak_alloc_MiB', 'realized_MB',
         'live_end_MB', 'dequantized_working_MB'])
    # breakdowns
    br = []
    for fac in ('length', 'position', 'distractors'):
        for val in sorted({c[fac] for c in cases}, key=str):
            sub = [c for c in cases if c[fac] == val]
            row = dict(factor=fac, value=val, n=len(sub))
            for m in METHODS:
                row[m] = float(np.mean([c['methods'][m]['correct'] for c in sub]))
            br.append(row)
    _md(br, tab / 'C_accuracy_breakdown.md', 'Exact-match accuracy by factor (10 prompts per grid cell; descriptive)')
    grid = []
    for key in sorted({(c['length'], c['position'], c['distractors']) for c in cases}, key=str):
        sub = [c for c in cases if (c['length'], c['position'], c['distractors']) == key]
        row = dict(length=key[0], position=key[1], distractors=key[2], n=len(sub))
        for m in METHODS:
            row[f'{m}_acc'] = float(np.mean([c['methods'][m]['correct'] for c in sub]))
            row[f'{m}_nll'] = float(np.mean([c['methods'][m]['answer_nll'] for c in sub]))
        grid.append(row)
    _csv(grid, tab / 'C_grid_full.csv')
    nl = [dict(factor=r['factor'], value=r['value'], **{m: float(np.mean([c['methods'][m]['answer_nll'] for c in cases if c[r['factor']] == r['value']])) for m in METHODS}) for r in br]
    _md(nl, tab / 'C_nll_breakdown.md', 'Reference-answer NLL by factor')
    # bootstrap
    pairs = [(m, 'fp16') for m in COMPRESSED] + [('question', 'sink_recent'), ('int4_kivi', 'int4_token'),
                                                 ('hybrid', 'question'), ('hybrid', 'int4_kivi')]
    boot = []
    for i, (a, b) in enumerate(pairs):
        for metric in ('correct', 'answer_nll'):
            r = paired_bootstrap(M(a, metric), M(b, metric), cfg['c_n_boot'], cfg['seed'] + i)
            boot.append(dict(comparison=f'{a} - {b}', metric='accuracy' if metric == 'correct' else 'answer_nll', **r))
        sub = ref_ok
        if sub.any():
            r = paired_bootstrap(np.array(M(a, 'correct'))[sub], np.array(M(b, 'correct'))[sub], cfg['c_n_boot'], cfg['seed'] + 100 + i)
            boot.append(dict(comparison=f'{a} - {b}', metric='accuracy | fp16 correct', **r))
    _md(boot, tab / 'C_bootstrap.md', f'Paired bootstrap over prompts ({cfg["c_n_boot"]} resamples), 95% percentile intervals')
    jdump(boot, tab / 'C_bootstrap.json')
    # figures
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for a, fac in zip(ax, ('length', 'position', 'distractors')):
        vals = sorted({c[fac] for c in cases}, key=str); w = 0.8 / len(METHODS)
        for i, m in enumerate(METHODS):
            a.bar(np.arange(len(vals)) + i * w, [np.mean([c['methods'][m]['correct'] for c in cases if c[fac] == v]) for v in vals],
                  w, label=m)
        a.set_xticks(np.arange(len(vals)) + 0.4 - w / 2); a.set_xticklabels([str(v) for v in vals]); a.set_xlabel(fac)
        a.set_ylabel('exact-match accuracy'); a.set_ylim(0, 1.05)
    ax[0].legend(fontsize=6); _save(fig, figd, 'C_accuracy_by_factor')
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for m in ('sink_recent', 'question', 'hybrid'):
        x = np.array([c['methods'][m].get('evidence_retained_frac') or np.nan for c in cases])
        y = np.array(M(m, 'answer_nll'), float)
        ax[0].scatter(x, y, s=8, label=m, alpha=0.7)
    ax[0].set_xlabel('fraction of evidence tokens kept in FP16 (mean over layer x KV head)'); ax[0].set_ylabel('answer NLL')
    ax[0].set_yscale('log'); ax[0].legend(fontsize=7)
    ax[1].bar(range(len(METHODS)), [np.mean(M(m, 'fraction_of_fp16')) for m in METHODS])
    ax[1].set_xticks(range(len(METHODS))); ax[1].set_xticklabels(METHODS, rotation=30, fontsize=7)
    ax[1].set_ylabel('stored bytes / FP16 bytes (context cache)'); _save(fig, figd, 'C_evidence_and_bytes')
    sysb = _opt(C / 'systems_benchmark.json', [])
    if sysb:
        flat = []
        for r in sysb:
            flat.append(dict(L=r['L'], B=r['B'], layout=r['layout'], status=r.get('status'), serialized_MB=(r.get('serialized_bytes') or 0) / 1e6,
                             fp16_MB=(r.get('fp16_bytes') or r.get('serialized_bytes') or 0) / 1e6,
                             pack_ms=r.get('pack', {}).get('mean_ms'), unpack_dequant_ms=r.get('unpack_dequant', {}).get('mean_ms'),
                             decode_step_ms=(r.get('decode_step_with_unpack') or r.get('decode_step') or {}).get('mean_ms'),
                             decode_step_fp16_ms=r.get('decode_step_fp16_ms') or (r.get('decode_step') or {}).get('mean_ms')))
        _md(flat, tab / 'C_packed_benchmark.md', 'C5: packed-cache encode/decode and decode-step latency (mean ms)')
        _csv(flat, tab / 'C_packed_benchmark.csv')
        q = [f for f in flat if f['layout'] != 'fp16' and f['pack_ms'] is not None]
        if q:
            fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
            labs = [f'{f["layout"]}\nL={f["L"]},B={f["B"]}' for f in q]
            for a, key, lab in zip(ax, ('pack_ms', 'unpack_dequant_ms', 'decode_step_ms'),
                                   ('pack (quantize + pack), ms', 'unpack + dequantize, ms', 'decode step incl. unpack, ms')):
                a.bar(range(len(q)), [f[key] for f in q])
                if key == 'decode_step_ms':
                    a.plot(range(len(q)), [f['decode_step_fp16_ms'] for f in q], 'k_', ms=12, label='FP16 step'); a.legend(fontsize=6)
                a.set_xticks(range(len(q))); a.set_xticklabels(labs, rotation=90, fontsize=5); a.set_ylabel(lab)
            _save(fig, figd, 'C_packed_benchmark')
    # qualitative
    lines = ['# Fixed qualitative cases (IDs fixed in config before the run)', '']
    for p in sorted((C / 'qualitative').glob('*.json')):
        q = jload(p)
        lines += [f'## {q["id"]} (gold {q["code"]})', '', f'Evidence: `{q["evidence_text"]}`', '',
                  '| method | correct | generation |', '|---|---|---|']
        lines += [f'| {m} | {q["correct"][m]} | `{q["generations"][m]!r}` |' for m in q['generations']]
        a, b = q['window']
        lines += ['', f'Tokens {a}-{b} around the evidence; numbers = fraction of (layer, KV head) pairs keeping the token in FP16:', '',
                  '| pos | token | evid | ' + ' | '.join(q['retained_frac']) + ' |', '|---|---|---|' + '---|' * len(q['retained_frac'])]
        for i, t in enumerate(q['tokens']):
            pos = a + i
            lines.append(f'| {pos} | `{t!r}` | {"E" if pos in q["evidence_tokens"] else ""}{"C" if pos in q["code_tokens"] else ""} | '
                         + ' | '.join(str(q['retained_frac'][m][i]) for m in q['retained_frac']) + ' |')
        lines.append('')
        z = C / 'qualitative' / f'{q["id"]}_masks.npz'
        if z.exists():
            d = np.load(z)
            fig, ax = plt.subplots(len(d.files), 1, figsize=(10, 1.1 * len(d.files)), sharex=True, squeeze=False)
            for a2, k in zip(ax[:, 0], d.files):
                a2.plot(d[k], lw=0.6); a2.set_ylabel(k, fontsize=6, rotation=0, ha='right')
                for e in q['evidence_tokens']:
                    a2.axvline(e, color='r', lw=0.3, alpha=0.4)
            ax[-1, 0].set_xlabel('context position (red = evidence tokens)')
            _save(fig, figd, f'C_selection_{q["id"]}')
    (C / 'qualitative' / 'README.md').write_text('\n'.join(lines))
    return dict(n_cases=len(cases), failed=[json.loads(l)['id'] for l in (C / 'case_errors.jsonl').read_text().splitlines()]
                if (C / 'case_errors.jsonl').exists() else [])


def run_all(out, cfg, total_s=None, extra=None):
    out = Path(out); tab = out / 'tables'; figd = out / 'figures'
    tab.mkdir(parents=True, exist_ok=True); figd.mkdir(parents=True, exist_ok=True)
    man = dict(mode=cfg['mode'], total_s=total_s, **(extra or {}))
    for name, fn in [('part_a', lambda: part_a(out, tab, figd)), ('part_b', lambda: part_b(out, tab, figd, cfg)),
                     ('part_c', lambda: part_c(out, tab, figd, cfg))]:
        try:
            man[name] = fn() or {}
        except Exception:
            man[name] = dict(analysis_error=traceback.format_exc()); print(man[name]['analysis_error'])
    man['part_b_operator_checks'] = _opt(out / 'part_b' / 'operator_checks.json')
    man['part_b_done'] = _opt(out / 'part_b' / 'part_b_done.json')
    man['part_c_done'] = _opt(out / 'part_c' / 'part_c_done.json')
    v = _opt(out / 'part_c' / 'validation.json')
    if v:
        man['part_c_validation'] = [dict(id=r['id'], chunked_max_abs=r['split_chunked']['max_abs_logit_diff'],
                                         stepwise_max_abs=r['split_stepwise']['max_abs_logit_diff'],
                                         retain_all_identical=r['retain_all']['identical'], finite=r['all_finite'])
                                    for r in v['rows']]
    jdump(man, out / 'run_manifest.json')
    return man
