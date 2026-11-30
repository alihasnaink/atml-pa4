"""Task 1 stages, called in order by the notebook. Each stage writes its outputs to disk and keeps what
later stages need in ws.state."""
from __future__ import annotations

import time, traceback

import torch

from ..common import jdump, jload
from .allocation import uniform_counts, target_pruned, p3_candidates, predicted_error, q3_alloc, Q3_DESIGNS
from .evaluation import dev_ppl, window_nll, ppl_summary
from .probes import sensitivity_probe, e2e_block_probe, awq_rescaling_check
from .quant import storage_fp16, q2_budget
from .runner import run_condition, do_prune, do_quant


def _timed(ws, key):
    class T:
        def __enter__(s): s.t = time.time()
        def __exit__(s, *a):
            ws.stage_times[key] = time.time() - s.t
            jdump(ws.stage_times, ws.out / 'stage_times.json')
    return T()


def _tag_s(s): return f's{int(round(s * 100))}'


def _hs_n(ws, full):
    return ws.cfg['hs_full'] if full else ws.cfg['hs_diag']


def stage_baseline(ws):
    with _timed(ws, 'baseline_s'):
        r = run_condition(ws, 'fp16', 'baseline', 'unchanged FP16', lambda: dict(storage=storage_fp16(ws)),
                          _hs_n(ws, True))
    assert r['status'] == 'ok', 'baseline failed; nothing after it is meaningful'
    return r


def stage_probes(ws):
    with _timed(ws, 'probe_s'):
        probe, scales = sensitivity_probe(ws)
    with _timed(ws, 'e2e_probe_s'):
        e2e = e2e_block_probe(ws, scales)
    ws.state.update(probe=probe, awq_scales=scales, e2e=e2e)


def stage_p1_p2(ws):
    with _timed(ws, 'P1_P2_s'):
        for s in ws.cfg['sparsities']:
            tag = _tag_s(s); counts = uniform_counts(ws, s)
            run_condition(ws, f'P1_mag_{tag}', 'P1', f'magnitude, uniform {s:.2f}',
                          lambda: do_prune(ws, 'magnitude', counts), _hs_n(ws, s == 0.5), dict(target_sparsity=s))
            run_condition(ws, f'P2_wanda_{tag}', 'P2', f'Wanda, uniform {s:.2f}',
                          lambda: do_prune(ws, 'wanda', counts, overlap=True), _hs_n(ws, s == 0.5),
                          dict(target_sparsity=s))


def stage_p3(ws):
    """Candidates scored on the development set; the choice is saved before any held-out run of P3."""
    probe = ws.state['probe']; curves = probe['curves']['wanda']
    sel, all_counts = {}, {}
    with _timed(ws, 'P3_selection_s'):
        for S in ws.cfg['p3_sparsities']:
            tag = _tag_s(S); cands = p3_candidates(ws, S, probe); all_counts[S] = cands; rows = {}
            for name, counts in cands.items():
                ws.restore(); t0 = time.time()
                do_prune(ws, 'wanda', counts)
                rows[name] = dict(dev=dev_ppl(ws), predicted_calib_error=predicted_error(ws, counts, curves),
                                  min_s=min(counts[k] / ws.n_p[k] for k in ws.keys),
                                  max_s=max(counts[k] / ws.n_p[k] for k in ws.keys),
                                  pruned=sum(counts.values()), target=target_pruned(ws, S), time_s=time.time() - t0)
                print(f'  P3 {tag} {name}: dev PPL {rows[name]["dev"]["ppl"]:.3f}', flush=True)
            rows['uniform_P2_reference'] = dict(dev=ws.results.get(f'P2_wanda_{tag}', {}).get('dev_c4'),
                                                predicted_calib_error=predicted_error(ws, uniform_counts(ws, S), curves))
            chosen = min(cands, key=lambda c: rows[c]['dev']['ppl'])
            sel[tag] = dict(sparsity=S, criterion='lowest C4 development perplexity', candidates=rows,
                            chosen=chosen, decided_at=time.strftime('%Y-%m-%d %H:%M:%S'))
            jdump(dict(sparsity=S, counts=cands[chosen]), ws.out / 'selection' / f'P3_{tag}_allocation.json')
        jdump(sel, ws.out / 'selection' / 'P3_dev_selection.json')
    ws.state.update(p3_selection=sel, p3_counts=all_counts)
    with _timed(ws, 'P3_final_s'):
        for S in ws.cfg['p3_sparsities']:
            tag = _tag_s(S); chosen = sel[tag]['chosen']; counts = all_counts[S][chosen]
            run_condition(ws, f'P3_{tag}', 'P3', f'Wanda, nonuniform ({chosen}) {S:.2f}',
                          lambda: do_prune(ws, 'wanda', counts, overlap=True), _hs_n(ws, S == 0.5),
                          dict(target_sparsity=S, design=chosen,
                               sparsity_map={k: counts[k] / ws.n_p[k] for k in ws.keys}))


def stage_q1_q2(ws):
    with _timed(ws, 'Q1_s'):
        for b in ws.cfg['bits']:
            bits = {k: b for k in ws.keys}
            run_condition(ws, f'Q1_rtn_w{b}', 'Q1', f'RTN INT{b} g{ws.gs}', lambda: do_quant(ws, bits, False),
                          _hs_n(ws, b in (4, 3)), dict(bits=b))
    with _timed(ws, 'awq_rescaling_check_s'):
        try:
            ws.state['fold_check'] = awq_rescaling_check(ws, 4)
        except Exception:
            ws.state['fold_check'] = dict(error=traceback.format_exc()); print(ws.state['fold_check']['error'])
            jdump(ws.state['fold_check'], ws.out / 'probe' / 'awq_rescaling_check.json')
    with _timed(ws, 'Q2_s'):
        for b in ws.cfg['bits']:
            bits = {k: b for k in ws.keys}
            run_condition(ws, f'Q2_awq_w{b}', 'Q2', f'AWQ-style INT{b} g{ws.gs}', lambda: do_quant(ws, bits, True),
                          _hs_n(ws, b in (4, 3)), dict(bits=b))
            r = ws.results[f'Q2_awq_w{b}']
            if r['status'] == 'ok':     # the analytic budget used by Q3 must equal the measured Q2 bytes
                assert r['storage']['eligible_bytes'] == q2_budget(ws, b), (r['storage']['eligible_bytes'], q2_budget(ws, b))


def stage_q3(ws):
    """Q3 must assign different widths to different projections, so an allocation that collapses to one width
    (identical to uniform Q2) is kept and reported as a retained design but is not eligible for selection."""
    probe, e2e = ws.state['probe'], ws.state['e2e']
    sel, all_bits = {}, {}
    designs = list(Q3_DESIGNS)
    with _timed(ws, 'Q3_selection_s'):
        for B in ws.cfg['q3_budgets']:
            tag = f'b{B}'; rows = {}; all_bits[B] = {}
            for d in designs:
                bits, used, budget = q3_alloc(ws, d, B, probe, e2e); all_bits[B][d] = bits
                hist = {b: sum(ws.n_p[k] for k in ws.keys if bits[k] == b) / ws.n_elig for b in ws.cfg['q3_bit_choices']}
                mixed = len(set(bits.values())) > 1
                row = dict(unit=Q3_DESIGNS[d][0], error_source=Q3_DESIGNS[d][1], allowed_bits=list(Q3_DESIGNS[d][2]),
                           packed_bytes=used, budget_bytes=budget, within_budget=used <= budget,
                           weight_fraction_by_bits=hist, mixed=mixed)
                if mixed:
                    ws.restore(); t0 = time.time()
                    do_quant(ws, bits, True)
                    row.update(dev=dev_ppl(ws), time_s=time.time() - t0)
                    print(f'  Q3 {tag} {d}: dev PPL {row["dev"]["ppl"]:.3f}, bytes {used}/{budget}', flush=True)
                else:
                    row.update(dev=ws.results.get(f'Q2_awq_w{B}', {}).get('dev_c4'),
                               note='collapsed to a single width = uniform Q2; not eligible as Q3')
                    print(f'  Q3 {tag} {d}: collapsed to uniform INT{set(bits.values())}', flush=True)
                rows[d] = row
            rows['uniform_Q2_reference'] = dict(dev=ws.results.get(f'Q2_awq_w{B}', {}).get('dev_c4'),
                                                budget_bytes=q2_budget(ws, B))
            eligible = [d for d in designs if rows[d]['mixed'] and rows[d]['within_budget']]
            if not eligible:
                print(f'  WARNING: no Q3 design produced a mixed allocation at {tag}; falling back', flush=True)
                eligible = [d for d in designs if rows[d].get('dev')] or designs[:1]
            chosen = min(eligible, key=lambda d: (rows[d].get('dev') or {}).get('ppl', float('inf')))
            sel[tag] = dict(budget=f'Q2 uniform INT{B} serialized bytes',
                            criterion='lowest C4 development perplexity among mixed-width allocations within budget',
                            candidates=rows, chosen=chosen, decided_at=time.strftime('%Y-%m-%d %H:%M:%S'))
            jdump(dict(budget_bits=B, bits=all_bits[B][chosen]), ws.out / 'selection' / f'Q3_{tag}_allocation.json')
        jdump(sel, ws.out / 'selection' / 'Q3_dev_selection.json')
    ws.state.update(q3_selection=sel, q3_bits=all_bits)
    with _timed(ws, 'Q3_final_s'):
        for B in ws.cfg['q3_budgets']:
            tag = f'b{B}'; chosen = sel[tag]['chosen']; bits = all_bits[B][chosen]
            name = f'Q3_mixed_{tag}'
            run_condition(ws, name, 'Q3', f'AWQ-style mixed {{2,3,4,8}} at the INT{B} budget ({chosen})',
                          lambda: do_quant(ws, bits, True), _hs_n(ws, True),
                          dict(budget_bits=B, design=chosen, budget_bytes=q2_budget(ws, B)))
            r = ws.results[name]
            if r['status'] == 'ok':
                r['within_budget'] = r['storage']['eligible_bytes'] <= q2_budget(ws, B)
                jdump(r, ws.out / 'conditions' / f'{name}.json')


def stage_nm24(ws):
    with _timed(ws, 'nm24_s'):
        run_condition(ws, 'P2_wanda24_s50', 'P2-2:4', 'Wanda, 2:4 in groups of 4 input channels',
                      lambda: do_prune(ws, 'wanda24', None, True), _hs_n(ws, False),
                      dict(target_sparsity=0.5, note='quality/representation study only; no sparse-kernel execution'))


def stage_posthoc(ws):
    """Held-out perplexity of every unselected P3/Q3 candidate. Runs after both selections were saved and
    never changes them; it tests whether the development/calibration criteria carried over."""
    out = {}
    if not ws.cfg['eval_unselected_candidates']:
        return out
    st = ws.state
    jobs = [(f'P3_{_tag_s(S)}_{c}', lambda c=c, S=S: do_prune(ws, 'wanda', st['p3_counts'][S][c]))
            for S in ws.cfg['p3_sparsities'] for c in st['p3_counts'][S]
            if c != st['p3_selection'][_tag_s(S)]['chosen']]
    jobs += [(f'Q3_b{B}_{d}', lambda d=d, B=B: do_quant(ws, st['q3_bits'][B][d], True))
             for B in ws.cfg['q3_budgets'] for d in st['q3_bits'][B] if d != st['q3_selection'][f'b{B}']['chosen']
             and st['q3_selection'][f'b{B}']['candidates'][d]['mixed']]
    with _timed(ws, 'posthoc_s'):
        for name, fn in jobs:
            try:
                ws.restore(); fn()
                out[name] = {suite: ppl_summary(*window_nll(ws, wins))
                             for suite, wins in [('wikitext2', ws.wiki_wins), ('c4val', ws.c4_wins)]}
                print(f'  post-hoc {name}: wiki {out[name]["wikitext2"]["ppl"]:.3f}', flush=True)
            except Exception:
                out[name] = dict(error=traceback.format_exc())
        jdump(out, ws.out / 'candidates_posthoc' / 'heldout_ppl_unselected.json')
    ws.restore()
    st['posthoc'] = out
    return out
