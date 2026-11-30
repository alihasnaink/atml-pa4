"""Allocation rules: turn sensitivity measurements into per-projection sparsities (P3) or bit widths (Q3)
under an exact budget."""
from __future__ import annotations

import heapq, math

import numpy as np

from .arch import PROJ, K
from .quant import q_bytes, q2_budget


def uniform_counts(ws, s):
    return {k: int(round(s * ws.n_p[k])) for k in ws.keys}


def target_pruned(ws, s):
    """Total eligible weights removed by P1/P2 at sparsity s; P3 must remove exactly this many."""
    return sum(uniform_counts(ws, s).values())


def units(ws, kind):
    if kind == 'proj':
        return [[k] for k in ws.keys]
    return [[K(li, p) for p in PROJ] for li in range(ws.L)]


# ---- P3 -----------------------------------------------------------------------------------------------
def greedy_sparsity(ws, unit_list, S, curves):
    """Every unit starts at the lower bound. Repeatedly raise the unit whose next grid step adds the least
    predicted calibration error per extra pruned weight. The last step is fractional, so the total pruned
    count is exact."""
    grid = np.array(ws.cfg['s_grid'])
    n = [sum(ws.n_p[k] for k in u) for u in unit_list]
    cv = [np.sum([curves[k] for k in u], axis=0) for u in unit_list]
    target = target_pruned(ws, S); pruned = grid[0] * sum(n)
    j = [0] * len(unit_list); s_unit = [grid[0]] * len(unit_list)
    cost = lambda i: (cv[i][j[i] + 1] - cv[i][j[i]]) / ((grid[j[i] + 1] - grid[j[i]]) * n[i])
    heap = [(cost(i), i) for i in range(len(unit_list))]; heapq.heapify(heap)
    while heap:
        _, i = heapq.heappop(heap)
        step = (grid[j[i] + 1] - grid[j[i]]) * n[i]
        if pruned + step >= target:
            s_unit[i] = grid[j[i]] + (target - pruned) / n[i]; break
        j[i] += 1; pruned += step; s_unit[i] = grid[j[i]]
        if j[i] + 1 < len(grid):
            heapq.heappush(heap, (cost(i), i))
    return {k: float(s_unit[i]) for i, u in enumerate(unit_list) for k in u}


def rescale_to_target(s0, w, S, lo, hi):
    """Shift all values by one constant so the weighted mean of clip(s0 + d, lo, hi) equals S."""
    a, b = -1.0, 1.0
    for _ in range(200):
        mid = (a + b) / 2
        if (np.clip(s0 + mid, lo, hi) * w).sum() / w.sum() < S: a = mid
        else: b = mid
    return np.clip(s0 + (a + b) / 2, lo, hi)


def owl_sparsity(ws, S, lam, owl_lod):
    """OWL: blocks with a larger share of outlier Wanda scores get lower sparsity, spread over
    [S - lam, S + lam] and shifted so the weighted mean is S within the bounds."""
    lo, hi = ws.cfg['p3_bounds']
    lod = np.array(owl_lod)
    norm = (lod - lod.min()) / max(lod.max() - lod.min(), 1e-12) * 2 * lam
    s_l = S - (norm - norm.mean())
    w = np.array([sum(ws.n_p[K(li, p)] for p in PROJ) for li in range(ws.L)], dtype=float)
    s_l = rescale_to_target(s_l, w, S, lo, hi)
    return {K(li, p): float(s_l[li]) for li in range(ws.L) for p in PROJ}


def counts_from_sparsity(ws, sp, S):
    """Integer weights to remove per projection, inside [lo, hi], summing exactly to the P1/P2 total."""
    lo_s, hi_s = ws.cfg['p3_bounds']
    bounds = {k: (math.ceil(lo_s * ws.n_p[k]), math.floor(hi_s * ws.n_p[k])) for k in ws.keys}
    counts = {k: min(max(int(round(sp[k] * ws.n_p[k])), bounds[k][0]), bounds[k][1]) for k in ws.keys}
    diff = target_pruned(ws, S) - sum(counts.values())
    for k in sorted(ws.keys, key=lambda k: -ws.n_p[k]):
        if diff == 0: break
        new = min(max(counts[k] + diff, bounds[k][0]), bounds[k][1]); diff -= new - counts[k]; counts[k] = new
    assert diff == 0 and sum(counts.values()) == target_pruned(ws, S)
    return counts


def predicted_error(ws, counts, curves):
    grid = ws.cfg['s_grid']
    return float(sum(np.interp(counts[k] / ws.n_p[k], grid, curves[k]) for k in ws.keys))


def p3_candidates(ws, S, probe):
    """The four nonuniform designs compared on the development set."""
    curves = probe['curves']['wanda']
    sp = {f'owl_lambda{lam:g}': owl_sparsity(ws, S, lam, probe['owl_lod']) for lam in ws.cfg['owl_lambdas']}
    sp['errgreedy_proj'] = greedy_sparsity(ws, units(ws, 'proj'), S, curves)
    sp['errgreedy_block'] = greedy_sparsity(ws, units(ws, 'block'), S, curves)
    return {name: counts_from_sparsity(ws, s, S) for name, s in sp.items()}


# ---- Q3 -----------------------------------------------------------------------------------------------
def mckp_greedy(options, budget):
    """Multiple-choice knapsack, greedy on each unit's lower convex hull of (bytes, error): start at the
    cheapest option and repeatedly take the upgrade with the largest error reduction per extra byte that
    still fits. options[u] = [(bytes, error, label), ...]."""
    hulls, choice, used, heap = [], [], 0, []
    for ui, opts in enumerate(options):
        hull = []
        for o in sorted(opts, key=lambda o: (o[0], o[1])):
            if hull and o[1] >= hull[-1][1]:
                continue
            while len(hull) >= 2:
                (b1, e1, _), (b2, e2, _) = hull[-2], hull[-1]
                if (e2 - e1) * (o[0] - b2) > (o[1] - e2) * (b2 - b1): hull.pop()
                else: break
            hull.append(o)
        hulls.append(hull); choice.append(0); used += hull[0][0]
        if len(hull) > 1:
            heapq.heappush(heap, (-(hull[0][1] - hull[1][1]) / (hull[1][0] - hull[0][0]), ui, 1))
    assert used <= budget, 'cheapest allocation exceeds the budget'
    while heap:
        _, ui, j = heapq.heappop(heap)
        h = hulls[ui]; db = h[j][0] - h[j - 1][0]
        if used + db <= budget:
            used += db; choice[ui] = j
            if j + 1 < len(h):
                heapq.heappush(heap, (-(h[j][1] - h[j + 1][1]) / (h[j + 1][0] - h[j][0]), ui, j + 1))
    return [hulls[u][choice[u]][2] for u in range(len(options))], used


def e2e_err(ws, delta, li):
    """Block probe error: clipped at 0 and made non-increasing in bit width."""
    e = {b: max(0.0, delta[b][li]) for b in ws.cfg['q3_bit_choices']}
    bs = sorted(e)
    for i in range(len(bs) - 2, -1, -1):
        e[bs[i]] = max(e[bs[i]], e[bs[i + 1]])
    return e


Q3_DESIGNS = {
    # name: (unit, error source, allowed bit widths)
    'local_proj': ('proj', 'local', (2, 3, 4, 8)),
    'local_proj_no2': ('proj', 'local', (3, 4, 8)),
    'e2e_block': ('block', 'e2e', (2, 3, 4, 8)),
    'e2e_split_proj': ('proj', 'e2e_split', (2, 3, 4, 8)),
}


def q3_alloc(ws, design, B, probe, e2e):
    """Bit width per projection within the packed-byte budget of uniform Q2 at B bits.
    'local_proj':      unit = projection, error = AWQ relative output error at b (local probe).
    'local_proj_no2':  the same, with 2-bit excluded (the block probe shows 2-bit is 5-20x worse than 3-bit).
    'e2e_block':       unit = block, error = calibration NLL increase when only that block is quantized.
    'e2e_split_proj':  unit = projection, error = the block's NLL increase at b, split among its projections in
                       proportion to n_params * local relative error at b (end-to-end scale, local ranking)."""
    unit, src, choices = Q3_DESIGNS[design]
    choices = [b for b in choices if b in ws.cfg['q3_bit_choices']]
    budget_w = q2_budget(ws, B) - ws.o_scale_bytes
    us = units(ws, unit)
    awq_err = lambda b, k: probe['awq_err'][b][k] if b in probe['awq_err'] else probe['awq_err'][str(b)][k]
    if src == 'local':
        err = lambda ui, b: awq_err(b, us[ui][0])
    elif src == 'e2e':
        E = [e2e_err(ws, e2e['delta_nll'], li) for li in range(ws.L)]
        err = lambda ui, b: E[ui][b]
    else:
        E = [e2e_err(ws, e2e['delta_nll'], li) for li in range(ws.L)]
        def err(ui, b):
            k = us[ui][0]; li = int(k.split('.')[0])
            w = {q: ws.n_p[q] * awq_err(b, q) for q in [K(li, p) for p in PROJ]}
            return E[li][b] * w[k] / max(sum(w.values()), 1e-30)
    opts = [[(sum(q_bytes(ws.shapes[k], b, ws.gs) for k in u), err(ui, b), b) for b in choices]
            for ui, u in enumerate(us)]
    choice, used = mckp_greedy(opts, budget_w)
    bits = {k: b for u, b in zip(us, choice) for k in u}
    return bits, used + ws.o_scale_bytes, budget_w + ws.o_scale_bytes
