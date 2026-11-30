"""Post-run analysis from the saved files: paired bootstrap CIs, tables, figures, qualitative cases and the
run manifest. It only reads results/task1, so it can be re-run without recomputing any condition."""
from __future__ import annotations

import csv, glob
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ..common import jdump, jload
from .arch import PROJ, SHORT, SHORT_NAMES, KEY_MOD, K

ORDER = (['fp16'] + [f'P1_mag_s{s}' for s in (25, 50, 75)] + [f'P2_wanda_s{s}' for s in (25, 50, 75)]
         + ['P3_s50', 'P3_s75', 'P2_wanda24_s50'] + [f'Q1_rtn_w{b}' for b in (8, 4, 3)]
         + [f'Q2_awq_w{b}' for b in (8, 4, 3)] + ['Q3_mixed_b4', 'Q3_mixed_b3'])


def load_results(out):
    res = {Path(p).stem: jload(p) for p in sorted(glob.glob(str(Path(out) / 'conditions' / '*.json')))}
    return res, {n: r for n, r in res.items() if r.get('status') == 'ok'}


def _opt(path, default=None):
    return jload(path) if Path(path).exists() else default


def load_ppl(out, name, suite):
    z = np.load(Path(out) / 'per_example' / f'{name}__{suite}.npz'); return z['nll'], z['cnt']


def load_hs(out, name):
    z = np.load(Path(out) / 'per_example' / f'{name}__hellaswag.npz')
    return z['ll'], z['gold'], z['clen'], z['order']


# ---- bootstrap ------------------------------------------------------------------------------------------
def bootstrap(ws):
    out, cfg = ws.out, ws.cfg
    _, ok = load_results(out)
    rng = np.random.default_rng(cfg['seed']); NB = cfg['n_boot']

    def boot_ppl(a, b):
        (na, ca), (nb, cb) = a, b
        assert np.array_equal(ca, cb), 'unpaired windows'
        idx = rng.integers(0, len(ca), size=(NB, len(ca)))
        d = np.exp(nb[idx].sum(1) / cb[idx].sum(1)) - np.exp(na[idx].sum(1) / ca[idx].sum(1))
        return dict(diff=float(np.exp(nb.sum() / cb.sum()) - np.exp(na.sum() / ca.sum())),
                    lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), n_windows=int(len(ca)))

    def boot_hs(a, b, metric):
        lla, ga, cla, oa = load_hs(out, a); llb, gb, clb, ob = load_hs(out, b)
        n = min(len(oa), len(ob)); assert np.array_equal(oa[:n], ob[:n])
        pick = (lambda ll, cl: ll.argmax(1)) if metric == 'acc' else (lambda ll, cl: (ll / cl).argmax(1))
        xa = (pick(lla[:n], cla[:n]) == ga[:n]).astype(float); xb = (pick(llb[:n], clb[:n]) == gb[:n]).astype(float)
        idx = rng.integers(0, n, size=(NB, n))
        d = (xb[idx] - xa[idx]).mean(1) * 100
        return dict(diff_pts=float((xb - xa).mean() * 100), lo=float(np.percentile(d, 2.5)),
                    hi=float(np.percentile(d, 97.5)), n=int(n))

    pairs = [('P2_wanda_s50', 'P3_s50', 'P3 − P2 @50%'), ('P2_wanda_s75', 'P3_s75', 'P3 − P2 @75%'),
             ('Q2_awq_w4', 'Q3_mixed_b4', 'Q3 − Q2 @INT4 budget'), ('Q2_awq_w3', 'Q3_mixed_b3', 'Q3 − Q2 @INT3 budget')]
    pairs += [(f'P1_mag_s{s}', f'P2_wanda_s{s}', f'P2 − P1 @{s}%') for s in (25, 50, 75)]
    pairs += [(f'Q1_rtn_w{b}', f'Q2_awq_w{b}', f'Q2 − Q1 @INT{b}') for b in (8, 4, 3)]
    pairs += [('P2_wanda_s50', 'P2_wanda24_s50', '2:4 − unstructured Wanda @50%')]
    pairs += [('fp16', n, f'{n} − FP16') for n in ORDER if n in ok and n != 'fp16']
    rows = []
    for a, b, label in pairs:
        if a not in ok or b not in ok: continue
        row = dict(label=label, A=a, B=b)
        for suite in ['wikitext2', 'c4val']:
            row[suite] = boot_ppl(load_ppl(out, a, suite), load_ppl(out, b, suite))
        row['hs_acc'] = boot_hs(a, b, 'acc'); row['hs_acc_norm'] = boot_hs(a, b, 'acc_norm')
        rows.append(row)
    jdump(dict(n_boot=NB, seed=cfg['seed'],
               method='paired percentile bootstrap. Perplexity: resample whole evaluation windows, pool NLL, '
                      'then exponentiate. HellaSwag: resample examples; differences in percentage points.',
               rows=rows), out / 'tables' / 'bootstrap_ci.json')
    f = lambda d, k='diff': f"{d[k]:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
    with open(out / 'tables' / 'bootstrap_ci.md', 'w') as fh:
        fh.write('| comparison (B − A) | ΔPPL WikiText-2 [95% CI] | ΔPPL C4 [95% CI] | Δacc (pts) | '
                 'Δacc_norm (pts) | HS n |\n|---|---|---|---|---|---|\n')
        for r in rows:
            fh.write(f"| {r['label']} | {f(r['wikitext2'])} | {f(r['c4val'])} | {f(r['hs_acc'], 'diff_pts')} | "
                     f"{f(r['hs_acc_norm'], 'diff_pts')} | {r['hs_acc']['n']} |\n")
    return rows


# ---- tables ---------------------------------------------------------------------------------------------
def tables(ws):
    out, cfg = ws.out, ws.cfg
    res, ok = load_results(out)
    base = ok['fp16']; pl = cfg['prefill_lens']
    summary = []
    for n in ORDER:
        r = res.get(n)
        if r is None: continue
        if r.get('status') != 'ok':
            summary.append(dict(condition=n, status=r.get('status'))); continue
        st, lat = r.get('storage', {}), r['latency']
        summary.append(dict(
            condition=n, family=r['family'], setting=r['setting'], status='ok',
            eligible_sparsity=round(r['achieved_sparsity'], 6), eligible_nonzeros=r['eligible_nonzeros'],
            bits_per_eligible=round(st.get('bits_per_eligible', float('nan')), 4),
            eligible_MB=round(st.get('eligible_bytes', 0) / 1e6, 3), model_MB=round(st.get('total_bytes', 0) / 1e6, 3),
            wiki_ppl=round(r['wikitext2']['ppl'], 4), d_wiki=round(r['wikitext2']['ppl'] - base['wikitext2']['ppl'], 4),
            c4_ppl=round(r['c4val']['ppl'], 4), d_c4=round(r['c4val']['ppl'] - base['c4val']['ppl'], 4),
            dev_ppl=round(r['dev_c4']['ppl'], 4), hs_n=r['hellaswag']['n'],
            hs_acc=round(r['hellaswag']['acc'] * 100, 2), hs_acc_norm=round(r['hellaswag']['acc_norm'] * 100, 2),
            hs512_acc_norm=round(r['hellaswag_diag']['acc_norm'] * 100, 2),
            d_hs512_acc_norm_pts=round((r['hellaswag_diag']['acc_norm'] - base['hellaswag_diag']['acc_norm']) * 100, 2),
            compress_s=round(r['compress_time_s'], 1), compress_peak_MiB=round(r['compress_peak_alloc_MiB'], 0),
            prefill_short_ms=round(lat[f'prefill_{pl[0]}']['mean_ms'], 2),
            prefill_long_ms=round(lat[f'prefill_{pl[1]}']['mean_ms'], 2),
            decode_ms=round(lat['decode']['mean_ms'], 2),
            peak_prefill_long_MiB=round(lat[f'prefill_{pl[1]}']['peak_alloc_MiB'], 0),
            weights_alloc_MiB=round(lat['weights_allocated_MiB'], 0)))
    keys = list(dict.fromkeys(k for r in summary for k in r))
    with open(out / 'tables' / 'summary.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(summary)
    cols = ['condition', 'eligible_sparsity', 'bits_per_eligible', 'model_MB', 'wiki_ppl', 'd_wiki', 'c4_ppl', 'd_c4',
            'hs_n', 'hs_acc', 'hs_acc_norm', 'hs512_acc_norm', 'd_hs512_acc_norm_pts', 'compress_s',
            'prefill_long_ms', 'decode_ms', 'peak_prefill_long_MiB']
    with open(out / 'tables' / 'summary.md', 'w') as fh:
        fh.write(f'Prefill: {pl[0]}/{pl[1]} tokens; decode: {cfg["decode_tokens"]} tokens after a '
                 f'{cfg["decode_prompt_len"]}-token prompt; batch 1; mean of {cfg["latency_reps"]} reps.\n\n')
        fh.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
        for r in summary:
            fh.write('| ' + ' | '.join(str(r.get(c, '')) for c in cols) + ' |\n')

    checks = []
    for n, r in ok.items():
        if r['family'] in ('P1', 'P2', 'P3') and r.get('target_pruned') is not None:
            checks.append(dict(condition=n, kind='pruned eligible weights', target=r['target_pruned'],
                               achieved=r['pruned_eligible'], match=r['target_pruned'] == r['pruned_eligible']))
        if r['family'] == 'Q3':
            checks.append(dict(condition=n, kind='serialized eligible bytes <= Q2 budget', target=r['budget_bytes'],
                               achieved=r['storage']['eligible_bytes'],
                               match=r['storage']['eligible_bytes'] <= r['budget_bytes']))
    jdump(checks, out / 'tables' / 'matched_budget_checks.json')

    with open(out / 'tables' / 'allocations.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['condition', 'layer', 'proj', 'sparsity_or_bits'])
        for n in ['P3_s50', 'P3_s75']:
            for k, v in ok.get(n, {}).get('sparsity_map', {}).items():
                li, p = k.split('.'); w.writerow([n, li, p, round(v, 5)])
        for n in ['Q3_mixed_b4', 'Q3_mixed_b3']:
            for k, v in ok.get(n, {}).get('bits_map', {}).items():
                li, p = k.split('.'); w.writerow([n, li, p, v])
    print((out / 'tables' / 'summary.md').read_text())
    return summary, checks


# ---- figures --------------------------------------------------------------------------------------------
def figures(ws):
    out, cfg, L = ws.out, ws.cfg, ws.L
    fig_dir = out / 'figures'
    _, ok = load_results(out)
    probe = jload(out / 'probe' / 'sensitivity_probe.json')
    e2e = jload(out / 'probe' / 'e2e_block_probe.json')['delta_nll']
    rms = np.load(out / 'probe' / 'activation_rms.npz')
    p3_sel = _opt(out / 'selection' / 'P3_dev_selection.json', {})
    q3_sel = _opt(out / 'selection' / 'Q3_dev_selection.json', {})
    posthoc = _opt(out / 'candidates_posthoc' / 'heldout_ppl_unselected.json', {})
    lo, hi = cfg['p3_bounds']; pl = cfg['prefill_lens']
    plt.rcParams.update({'figure.dpi': 130, 'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3})

    def save(fig, name):
        fig.tight_layout(); fig.savefig(fig_dir / f'{name}.png'); fig.savefig(fig_dir / f'{name}.pdf'); plt.close(fig)

    def get(n, path):
        r = ok.get(n)
        for p in path:
            if r is None: return np.nan
            r = r.get(p)
        return np.nan if r is None else r

    def grid_map(d):
        return np.array([[d[K(li, p)] for p in PROJ] for li in range(L)], dtype=float)

    metrics = [(['wikitext2', 'ppl'], 'WikiText-2 PPL'), (['c4val', 'ppl'], 'C4 validation PPL'),
               (['hellaswag_diag', 'acc_norm'], f'HellaSwag acc_norm (first {cfg["hs_diag"]})')]

    # 1. pruning quality vs sparsity
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for a, (path, lab) in zip(ax, metrics):
        for fam, names, m in [('P1 magnitude', [f'P1_mag_s{s}' for s in (25, 50, 75)], 'o-'),
                              ('P2 Wanda', [f'P2_wanda_s{s}' for s in (25, 50, 75)], 's-'),
                              ('P3 nonuniform', ['P3_s50', 'P3_s75'], '^-')]:
            a.plot([get(n, ['achieved_sparsity']) for n in names], [get(n, path) for n in names], m, label=fam)
        a.plot([get('P2_wanda24_s50', ['achieved_sparsity'])], [get('P2_wanda24_s50', path)], 'kx', ms=8, label='Wanda 2:4')
        a.axhline(get('fp16', path), color='gray', ls='--', label='FP16')
        a.set_xlabel('eligible-weight sparsity'); a.set_ylabel(lab)
        if 'PPL' in lab: a.set_yscale('log')
    ax[0].legend(fontsize=7); save(fig, 'fig1_pruning_quality_vs_sparsity')

    # 2. quantization quality vs serialized bytes
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for a, (path, lab) in zip(ax, metrics):
        for fam, names, m in [('Q1 RTN', [f'Q1_rtn_w{b}' for b in (8, 4, 3)], 'o-'),
                              ('Q2 AWQ-style', [f'Q2_awq_w{b}' for b in (8, 4, 3)], 's-'),
                              ('Q3 mixed', ['Q3_mixed_b4', 'Q3_mixed_b3'], '^-')]:
            a.plot([get(n, ['storage', 'eligible_bytes']) / 1e6 for n in names], [get(n, path) for n in names], m, label=fam)
        a.axhline(get('fp16', path), color='gray', ls='--', label='FP16')
        a.set_xlabel('serialized eligible weights (MB, incl. metadata)'); a.set_ylabel(lab)
        if 'PPL' in lab: a.set_yscale('log')
    ax[0].legend(fontsize=7); save(fig, 'fig2_quantization_quality_vs_bytes')

    # 3. per-block calibration error of the pruning methods
    fig, ax = plt.subplots(2, 3, figsize=(11, 5), sharex=True)
    for j, s in enumerate((25, 50, 75)):
        for n, lab in [(f'P1_mag_s{s}', 'P1 magnitude'), (f'P2_wanda_s{s}', 'P2 Wanda'), (f'P3_s{s}', 'P3')]:
            p = out / 'layer_errors' / f'{n}.json'
            if not p.exists(): continue
            lg = jload(p)['layers']
            ax[0, j].semilogy([e['local_relerr_update'] for e in lg], label=lab)
            ax[1, j].semilogy([e['cum_relerr'] for e in lg], label=lab)
        ax[0, j].set_title(f'{s}% sparsity'); ax[1, j].set_xlabel('block')
    ax[0, 0].set_ylabel('local error / ‖dense block update‖²'); ax[1, 0].set_ylabel('cumulative rel. error')
    ax[0, 0].legend(fontsize=7); save(fig, 'fig3_layer_output_error_pruning')

    # 4. P3 sensitivity and sparsity maps
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.2))
    i5 = cfg['s_grid'].index(0.5)
    im = ax[0].imshow(np.log10(grid_map({k: v[i5] for k, v in probe['curves']['wanda'].items()})), aspect='auto')
    fig.colorbar(im, ax=ax[0]); ax[0].set_title('log10 rel. output error,\nWanda 50% (calibration probe)')
    for a, n in zip(ax[1:], ['P3_s50', 'P3_s75']):
        if n in ok:
            im = a.imshow(grid_map(ok[n]['sparsity_map']), aspect='auto', cmap='magma', vmin=lo, vmax=hi)
            fig.colorbar(im, ax=a); a.set_title(f"{n} sparsity ({ok[n]['design']})")
    for a in ax:
        a.set_xticks(range(7)); a.set_xticklabels(SHORT_NAMES, rotation=45); a.set_ylabel('block')
    save(fig, 'fig4_p3_sensitivity_and_allocation')
    fig, a = plt.subplots(figsize=(5, 3.2))
    a.plot(probe['owl_lod'], 'o-'); a.set_xlabel('block'); a.set_ylabel(f"OWL outlier ratio (M={cfg['owl_M']:g})")
    save(fig, 'fig4b_owl_outlier_ratio')

    # 5. Q3 sensitivity and bit maps
    fig, ax = plt.subplots(1, 4, figsize=(13, 4.2))
    im = ax[0].imshow(np.log10(grid_map(probe['awq_err']['3'])), aspect='auto'); fig.colorbar(im, ax=ax[0])
    ax[0].set_title('log10 rel. output error,\nAWQ-style INT3 (local probe)')
    ax[0].set_xticks(range(7)); ax[0].set_xticklabels(SHORT_NAMES, rotation=45); ax[0].set_ylabel('block')
    for b, v in e2e.items():
        ax[1].plot([max(x, 1e-6) for x in v], 'o-', ms=3, label=f'INT{b}')
    ax[1].set_yscale('log'); ax[1].set_xlabel('block'); ax[1].set_ylabel('Δ calibration NLL (one block quantized)')
    ax[1].legend(fontsize=7); ax[1].set_title('end-to-end block probe')
    for a, n in zip(ax[2:], ['Q3_mixed_b4', 'Q3_mixed_b3']):
        if n in ok:
            im = a.imshow(grid_map(ok[n]['bits_map']), aspect='auto', cmap='cividis', vmin=2, vmax=8)
            fig.colorbar(im, ax=a); a.set_title(f"{n} bits ({ok[n]['design']})")
            a.set_xticks(range(7)); a.set_xticklabels(SHORT_NAMES, rotation=45)
    save(fig, 'fig5_q3_sensitivity_and_bits')

    # 6. RQ1: magnitude vs activation-aware removal
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    cm, cw = probe['curves']['magnitude'], probe['curves']['wanda']
    for p in PROJ:
        ratio = [np.mean([cm[K(li, p)][i] / max(cw[K(li, p)][i], 1e-30) for li in range(L)])
                 for i in range(len(cfg['s_grid']))]
        ax[0].plot(cfg['s_grid'], ratio, label=SHORT[p])
    ax[0].set_yscale('log'); ax[0].set_xlabel('sparsity'); ax[0].set_ylabel('mean e_magnitude / e_Wanda')
    ax[0].legend(fontsize=7, ncol=2); ax[0].set_title('calibration output error ratio')
    for s in (25, 50, 75):
        p = out / 'layer_errors' / f'P2_wanda_s{s}.json'
        if not p.exists(): continue
        lg = jload(p)['layers']
        ax[1].plot(SHORT_NAMES, [np.mean([e['proj'][sh]['overlap_with_magnitude'] for e in lg]) for sh in SHORT_NAMES],
                   'o-', label=f'{s}%')
    ax[1].set_ylabel('share of Wanda-pruned weights\nalso pruned by magnitude'); ax[1].legend(fontsize=7)
    for gk in KEY_MOD:
        ax[2].plot([float(rms[f'{li}.{gk}'].max() / np.median(rms[f'{li}.{gk}'])) for li in range(L)], label=gk)
    ax[2].set_yscale('log'); ax[2].set_xlabel('block'); ax[2].set_ylabel('input-channel RMS max/median')
    ax[2].legend(fontsize=7); save(fig, 'fig6_rq1_magnitude_vs_activation')

    # 7. calibration / development criteria vs held-out quality
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for n, r in ok.items():
        p = out / 'layer_errors' / f'{n}.json'
        if not p.exists(): continue
        fin = jload(p)['layers'][-1]['cum_relerr']
        ax[0].scatter(fin, r['wikitext2']['ppl'], s=14); ax[0].annotate(n, (fin, r['wikitext2']['ppl']), fontsize=5)
    ax[0].set_xscale('log'); ax[0].set_yscale('log')
    ax[0].set_xlabel('final-block cumulative calibration error'); ax[0].set_ylabel('WikiText-2 PPL')
    pts = []
    for fam, sel, final_name, ref in [('P3', p3_sel, lambda t: f'P3_{t}', 'uniform_P2_reference'),
                                      ('Q3', q3_sel, lambda t: f'Q3_mixed_{t}', 'uniform_Q2_reference')]:
        for tag, s in sel.items():
            for c, row in s['candidates'].items():
                if c == ref or not row.get('dev'): continue
                test = (ok.get(final_name(tag), {}).get('wikitext2', {}).get('ppl') if c == s['chosen']
                        else posthoc.get(f'{fam}_{tag}_{c}', {}).get('wikitext2', {}).get('ppl'))
                if test: pts.append((row['dev']['ppl'], test, f'{fam} {tag} {c}', c == s['chosen']))
    for d, t, lab, chosen in pts:
        ax[1].scatter(d, t, marker='*' if chosen else 'o', s=40 if chosen else 14); ax[1].annotate(lab, (d, t), fontsize=5)
    ax[1].set_xscale('log'); ax[1].set_yscale('log')
    ax[1].set_xlabel('C4 development PPL (selection)'); ax[1].set_ylabel('WikiText-2 PPL (held-out, post hoc)')
    ax[1].set_title('★ = selected', fontsize=8)
    save(fig, 'fig7_calibration_vs_heldout')

    # 8. serialized size vs measured runtime resources
    names = [n for n in ORDER if n in ok]
    x = np.arange(len(names))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    ax[0].bar(x - 0.2, [ok[n]['storage']['total_bytes'] / ok['fp16']['storage']['total_bytes'] for n in names], 0.4,
              label='serialized size / FP16')
    ax[0].bar(x + 0.2, [ok[n]['latency']['weights_allocated_MiB'] / ok['fp16']['latency']['weights_allocated_MiB']
                        for n in names], 0.4, label='allocated GPU weights / FP16')
    ax[0].legend(fontsize=7)
    ax[1].bar(x, [ok[n]['latency'][f'prefill_{pl[1]}']['mean_ms'] for n in names],
              yerr=[ok[n]['latency'][f'prefill_{pl[1]}']['std_ms'] for n in names])
    ax[1].set_ylabel(f'prefill {pl[1]} tokens (ms, dense FP16 kernels)')
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(names, rotation=70, fontsize=6)
    save(fig, 'fig8_theoretical_vs_measured_resources')
    print(sorted(p.name for p in fig_dir.glob('*.png')))


# ---- qualitative cases ----------------------------------------------------------------------------------
def qualitative(ws):
    """Fixed selection rule: HellaSwag manifest orders cfg['qualitative_hs_orders'] for every condition; per
    condition, the first three diagnostic-subset examples (by order) that flip correct->wrong and
    wrong->correct under acc_norm relative to FP16; greedy continuations of the first WikiText-2 windows."""
    out, cfg = ws.out, ws.cfg
    _, ok = load_results(out)
    q = out / 'qualitative'
    names = [n for n in ORDER if n in ok]
    with open(q / 'hellaswag_fixed_cases.md', 'w') as fh:
        for o in cfg['qualitative_hs_orders']:
            it = ws.hs_items[o]
            fh.write(f"### HellaSwag order {o} (gold = {it['gold']})\n\n**Context:** {it['query']}\n\n")
            for j, c in enumerate(it['choices']):
                fh.write(f'{j}. {c}\n')
            fh.write('\n| condition | LL/char 0 | LL/char 1 | LL/char 2 | LL/char 3 | prediction |\n'
                     '|---|---|---|---|---|---|\n')
            for n in names:
                ll, gold, clen, order = load_hs(out, n)
                pos = int(np.where(order == o)[0][0]); v = ll[pos] / clen[pos]
                fh.write(f'| {n} | ' + ' | '.join(f'{x:.4f}' for x in v)
                         + f' | {int(v.argmax())} {"✓" if v.argmax() == gold[pos] else "✗"} |\n')
            fh.write('\n')
    ll0, g0, c0, o0 = load_hs(out, 'fp16'); nd = min(cfg['hs_diag'], len(o0))
    ok0 = (ll0[:nd] / c0[:nd]).argmax(1) == g0[:nd]
    flips = {}
    for n in names:
        if n == 'fp16': continue
        ll, g, c, o = load_hs(out, n); okn = (ll[:nd] / c[:nd]).argmax(1) == g[:nd]
        flips[n] = dict(n=int(nd), correct_to_wrong=int((ok0 & ~okn).sum()), wrong_to_correct=int((~ok0 & okn).sum()),
                        examples_correct_to_wrong=o[:nd][ok0 & ~okn][:3].tolist(),
                        examples_wrong_to_correct=o[:nd][~ok0 & okn][:3].tolist())
    jdump(flips, q / 'hellaswag_flips_vs_fp16.json')
    with open(q / 'continuations.md', 'w') as fh:
        for i, p in enumerate(ws.cont_prompts):
            fh.write(f'### Prompt {i}\n\n> {ws.tok.decode(p)}\n\n')
            for n in names:
                fh.write(f"- **{n}:** {ok[n]['continuations'][i]['greedy_continuation']!r}\n")
            fh.write('\n')


def manifest(ws, total_s):
    res, _ = load_results(ws.out)
    p3 = _opt(ws.out / 'selection' / 'P3_dev_selection.json', {})
    q3 = _opt(ws.out / 'selection' / 'Q3_dev_selection.json', {})
    m = dict(mode=ws.cfg['mode'], total_s=total_s, stage_times_s=ws.stage_times,
             conditions={n: r.get('status') for n, r in res.items()},
             failed=[n for n, r in res.items() if r.get('status') != 'ok'],
             p3_selection={k: v['chosen'] for k, v in p3.items()},
             q3_selection={k: v['chosen'] for k, v in q3.items()},
             matched_budget_checks=_opt(ws.out / 'tables' / 'matched_budget_checks.json'),
             awq_rescaling_check=_opt(ws.out / 'probe' / 'awq_rescaling_check.json'))
    jdump(m, ws.out / 'run_manifest.json')
    return m


def run_all(ws, total_s):
    """Each part is independent; a failure is printed and the rest still run."""
    import traceback
    for fn in (bootstrap, tables, figures, qualitative):
        try:
            fn(ws)
        except Exception:
            print(f'{fn.__name__} failed:\n{traceback.format_exc()}')
    return manifest(ws, total_s)
