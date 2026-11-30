"""Part A (A1-A3): correctness and cost of dense, tiled and SDPA causal attention on identical tensors."""
from __future__ import annotations

import time, traceback

import numpy as np
import torch

from ..common import jdump, sync, reset_peak, free_mem
from .attention_ops import (dense_attention, tiled_attention, tiled_attention_recompute, sdpa, SDPA_BACKENDS,
                            dispatched_sdpa_backend)

DT = {'float32': torch.float32, 'float16': torch.float16}


def make_qkv(cfg, L, dtype, dev, seed=None, scale=1.0):
    g = torch.Generator(device='cpu').manual_seed(cfg['seed'] + L if seed is None else seed)
    shp = (cfg['a_B'], cfg['a_H'], L, cfg['a_d'])
    q, k, v, dO = (torch.randn(shp, generator=g) for _ in range(4))
    q, k = q * scale, k * scale
    return [t.to(dev, DT[dtype]) for t in (q, k, v)] + [dO.to(dev, DT[dtype])]


def reference(q, k, v, dO):
    """Dense FP32 reference output and gradients, one (batch, head) at a time so it is feasible at every L."""
    q, k, v, dO = (t.float() for t in (q, k, v, dO))
    O = torch.empty_like(q); dQ = torch.empty_like(q); dK = torch.empty_like(k); dV = torch.empty_like(v)
    for b in range(q.shape[0]):
        for h in range(q.shape[1]):
            qq, kk, vv = (t[b:b + 1, h:h + 1].clone().requires_grad_(True) for t in (q, k, v))
            o = dense_attention(qq, kk, vv)
            o.backward(dO[b:b + 1, h:h + 1])
            O[b, h], dQ[b, h], dK[b, h], dV[b, h] = o[0, 0].detach(), qq.grad[0, 0], kk.grad[0, 0], vv.grad[0, 0]
            del qq, kk, vv, o
    return O, dQ, dK, dV


def errs(x, ref):
    x = x.float(); d = (x - ref).abs()
    finite = bool(torch.isfinite(x).all())
    return dict(max_abs=float(d.max()) if finite else float('nan'), mean_abs=float(d.mean()) if finite else float('nan'),
                rel_fro=float(torch.linalg.norm(x - ref) / torch.linalg.norm(ref).clamp_min(1e-30)) if finite else float('nan'),
                finite=finite)


def impls(cfg):
    t = cfg['a_tile']
    out = {'dense': lambda q, k, v: dense_attention(q, k, v),
           'tiled_autograd': lambda q, k, v: tiled_attention(q, k, v, tile=t),
           'tiled_recompute': lambda q, k, v: tiled_attention_recompute(q, k, v, tile=t),
           'sdpa_default': lambda q, k, v: sdpa(q, k, v)}
    for be in SDPA_BACKENDS:
        out[f'sdpa_{be.lower()}'] = (lambda b: (lambda q, k, v: sdpa(q, k, v, backend=b)))(be)
    return out


def dense_bytes_estimate(cfg, L, dtype, backward):
    """Rough bytes of the L x L intermediates of the explicit dense implementation (FP32 scores, exp, P cast)."""
    n = cfg['a_B'] * cfg['a_H'] * L * L
    per = 4 + 4 + 4 + (2 if dtype == 'float16' else 0) + 1
    return n * per * (2.2 if backward else 1.0)


def run_correctness(cfg, dev, out):
    """Output and gradient error vs the FP32 reference for every implementation, dtype and length."""
    rows = []
    fns = impls(cfg)
    for L in cfg['a_lengths']:
        q32, k32, v32, dO32 = make_qkv(cfg, L, 'float32', dev)
        ref = reference(q32, k32, v32, dO32)
        for dtype in cfg['a_dtypes']:
            if dtype == 'float16' and dev.type == 'cpu':
                continue
            q, k, v, dO = (t.to(DT[dtype]) for t in (q32, k32, v32, dO32))
            for name, fn in fns.items():
                row = dict(L=L, dtype=dtype, impl=name)
                if name == 'dense' and dev.type == 'cuda':
                    need = dense_bytes_estimate(cfg, L, dtype, True)
                    free = torch.cuda.mem_get_info(dev)[0]
                    if need > cfg['a_mem_safety'] * free:
                        row.update(status='skipped', reason=f'estimated {need / 2**30:.1f} GiB > free {free / 2**30:.1f} GiB')
                        rows.append(row); continue
                try:
                    qq, kk, vv = (t.clone().requires_grad_(True) for t in (q, k, v))
                    o = fn(qq, kk, vv)
                    o.backward(dO)
                    row.update(status='ok', out=errs(o.detach(), ref[0]), dq=errs(qq.grad, ref[1]),
                               dk=errs(kk.grad, ref[2]), dv=errs(vv.grad, ref[3]))
                except torch.cuda.OutOfMemoryError:
                    row.update(status='oom')
                except Exception as e:
                    row.update(status='unsupported', reason=f'{type(e).__name__}: {str(e).splitlines()[0][:200]}')
                finally:
                    qq = kk = vv = o = None; free_mem(dev)
                rows.append(row)
                print(f'  A err L={L} {dtype} {name}: {row["status"]}'
                      + (f' out.max={row["out"]["max_abs"]:.2e} dq.max={row["dq"]["max_abs"]:.2e}' if row['status'] == 'ok' else ''),
                      flush=True)
        del ref; free_mem(dev)
    jdump(rows, out / 'correctness.json')
    return rows


def run_tile_sweep(cfg, dev, out):
    rows = []
    for L in cfg['a_tile_check_lengths']:
        q32, k32, v32, dO32 = make_qkv(cfg, L, 'float32', dev)
        ref = reference(q32, k32, v32, dO32)
        for dtype in cfg['a_dtypes']:
            if dtype == 'float16' and dev.type == 'cpu':
                continue
            q, k, v, dO = (t.to(DT[dtype]) for t in (q32, k32, v32, dO32))
            for tile in cfg['a_tile_sizes']:
                for name, fn in [('tiled_autograd', lambda a, b, c: tiled_attention(a, b, c, tile=tile)),
                                 ('tiled_recompute', lambda a, b, c: tiled_attention_recompute(a, b, c, tile=tile))]:
                    qq, kk, vv = (t.clone().requires_grad_(True) for t in (q, k, v))
                    o = fn(qq, kk, vv); o.backward(dO)
                    rows.append(dict(L=L, dtype=dtype, tile=tile, impl=name, out=errs(o.detach(), ref[0]),
                                     dq=errs(qq.grad, ref[1]), dk=errs(kk.grad, ref[2]), dv=errs(vv.grad, ref[3])))
    jdump(rows, out / 'tile_sweep.json')
    return rows


def run_causality(cfg, dev, out):
    """Perturb keys/values at positions >= L/2; outputs at earlier positions must not change."""
    rows = []
    L = cfg['a_tile_check_lengths'][-1]
    for dtype in cfg['a_dtypes']:
        if dtype == 'float16' and dev.type == 'cpu':
            continue
        q, k, v, _ = make_qkv(cfg, L, dtype, dev)
        k2, v2 = k.clone(), v.clone(); t0 = L // 2
        k2[:, :, t0:] += torch.randn_like(k2[:, :, t0:]) * 3; v2[:, :, t0:] += torch.randn_like(v2[:, :, t0:]) * 3
        for name, fn in impls(cfg).items():
            try:
                with torch.no_grad():
                    a, b = fn(q, k, v), fn(q, k2, v2)
                rows.append(dict(dtype=dtype, impl=name, L=L, t0=t0,
                                 max_change_before_t0=float((a[:, :, :t0].float() - b[:, :, :t0].float()).abs().max()),
                                 max_change_after_t0=float((a[:, :, t0:].float() - b[:, :, t0:].float()).abs().max())))
            except Exception as e:
                rows.append(dict(dtype=dtype, impl=name, status=f'unsupported: {type(e).__name__}'))
    jdump(rows, out / 'causality.json')
    return rows


def run_edge_cases(cfg, dev, out):
    """(1) extreme scores (q, k scaled by a_extreme_scale), (2) rows with no admissible key (key padding mask
    masking the first 16 keys, so queries 0-15 see nothing; reference output defined as 0)."""
    rows = []
    L = cfg['a_tile_check_lengths'][0]
    q32, k32, v32, dO32 = make_qkv(cfg, L, 'float32', dev, scale=cfg['a_extreme_scale'])
    ref = reference(q32, k32, v32, dO32)
    for dtype in cfg['a_dtypes']:
        if dtype == 'float16' and dev.type == 'cpu':
            continue
        q, k, v, dO = (t.to(DT[dtype]) for t in (q32, k32, v32, dO32))
        raw = (q.float() @ k.float().transpose(-1, -2)).abs().max()
        for name, fn in impls(cfg).items():
            row = dict(case='extreme_scores', dtype=dtype, impl=name, L=L, scale=cfg['a_extreme_scale'],
                       max_abs_raw_score=float(raw), fp16_max=65504.0)
            try:
                qq, kk, vv = (t.clone().requires_grad_(True) for t in (q, k, v))
                o = fn(qq, kk, vv); o.backward(dO)
                row.update(status='ok', out=errs(o.detach(), ref[0]), dq=errs(qq.grad, ref[1]))
            except Exception as e:
                row.update(status=f'error: {type(e).__name__}')
            rows.append(row)
    q32, k32, v32, _ = make_qkv(cfg, L, 'float32', dev)
    km = torch.ones(q32.shape[0], L, dtype=torch.bool, device=dev); km[:, :16] = False
    ref_o = dense_attention(q32, k32, v32, key_mask=km)
    assert float(ref_o[:, :, :16].abs().max()) == 0.0
    allow = (torch.ones(L, L, dtype=torch.bool, device=dev).tril()[None, None] & km[:, None, None, :])
    for dtype in cfg['a_dtypes']:
        if dtype == 'float16' and dev.type == 'cpu':
            continue
        q, k, v = (t.to(DT[dtype]) for t in (q32, k32, v32))
        cands = {'dense': lambda: dense_attention(q, k, v, key_mask=km),
                 'tiled_autograd': lambda: tiled_attention(q, k, v, tile=cfg['a_tile'], key_mask=km),
                 'sdpa_default_boolmask': lambda: sdpa(q, k, v, attn_mask=allow, causal=False)}
        for be in SDPA_BACKENDS:
            cands[f'sdpa_{be.lower()}_boolmask'] = (lambda b: (lambda: sdpa(q, k, v, backend=b, attn_mask=allow, causal=False)))(be)
        for name, fn in cands.items():
            row = dict(case='all_masked_rows', dtype=dtype, impl=name, L=L, masked_rows=16)
            try:
                with torch.no_grad():
                    o = fn().float()
                row.update(status='ok', masked_rows_nan=bool(torch.isnan(o[:, :, :16]).any()),
                           masked_rows_max_abs=float(torch.nan_to_num(o[:, :, :16], nan=float('inf')).abs().max()),
                           other_rows=errs(o[:, :, 16:], ref_o[:, :, 16:]))
            except Exception as e:
                row.update(status=f'unsupported: {type(e).__name__}')
            rows.append(row)
    jdump(rows, out / 'edge_cases.json')
    return rows


def _time(fn, dev, warmup, reps):
    for _ in range(warmup):
        fn()
    sync(dev)
    ts = []
    for _ in range(reps):
        sync(dev); t = time.perf_counter(); fn(); sync(dev); ts.append((time.perf_counter() - t) * 1e3)
    return dict(mean_ms=float(np.mean(ts)), std_ms=float(np.std(ts)), median_ms=float(np.median(ts)),
                min_ms=float(np.min(ts)), reps=reps, warmup=warmup)


def run_benchmark(cfg, dev, out):
    """Forward and forward+backward latency, and peak allocated/reserved memory above the inputs."""
    rows = []
    for dtype in cfg['a_dtypes']:
        if dtype == 'float16' and dev.type == 'cpu':
            continue
        for L in cfg['a_lengths']:
            q, k, v, dO = make_qkv(cfg, L, dtype, dev)
            disp = dispatched_sdpa_backend(q, k, v) if dev.type == 'cuda' else 'cpu'
            for name, fn in impls(cfg).items():
                row = dict(L=L, dtype=dtype, impl=name, sdpa_dispatched=disp if name == 'sdpa_default' else None)
                if name == 'dense' and dev.type == 'cuda':
                    need = dense_bytes_estimate(cfg, L, dtype, True)
                    free = torch.cuda.mem_get_info(dev)[0]
                    if need > cfg['a_mem_safety'] * free:
                        row.update(status='skipped', reason=f'estimated {need / 2**30:.1f} GiB > free {free / 2**30:.1f} GiB')
                        rows.append(row); print(f'  A bench {dtype} L={L} {name}: skipped', flush=True); continue
                try:
                    base_alloc = torch.cuda.memory_allocated(dev) if dev.type == 'cuda' else 0
                    with torch.no_grad():
                        reset_peak(dev); fn(q, k, v); sync(dev)
                        if dev.type == 'cuda':
                            row['fwd_peak_alloc_MiB'] = (torch.cuda.max_memory_allocated(dev) - base_alloc) / 2**20
                            row['fwd_peak_reserved_MiB'] = torch.cuda.max_memory_reserved(dev) / 2**20
                        row['fwd'] = _time(lambda: fn(q, k, v), dev, cfg['a_warmup'], cfg['a_reps'])
                    qq, kk, vv = (t.clone().requires_grad_(True) for t in (q, k, v))

                    def fb():
                        qq.grad = kk.grad = vv.grad = None
                        fn(qq, kk, vv).backward(dO)
                    free_mem(dev); reset_peak(dev); fb(); sync(dev)
                    if dev.type == 'cuda':
                        row['fwdbwd_peak_alloc_MiB'] = (torch.cuda.max_memory_allocated(dev) - base_alloc) / 2**20
                        row['fwdbwd_peak_reserved_MiB'] = torch.cuda.max_memory_reserved(dev) / 2**20
                    row['fwdbwd'] = _time(fb, dev, cfg['a_warmup'], cfg['a_reps'])
                    row['status'] = 'ok'
                except torch.cuda.OutOfMemoryError:
                    row['status'] = 'oom'
                except Exception as e:
                    row.update(status='unsupported', reason=f'{type(e).__name__}: {str(e).splitlines()[0][:200]}')
                finally:
                    qq = kk = vv = None; free_mem(dev)
                rows.append(row)
                if row['status'] == 'ok':
                    print(f'  A bench {dtype} L={L} {name}: fwd {row["fwd"]["mean_ms"]:.2f} ms, '
                          f'fwd+bwd {row["fwdbwd"]["mean_ms"]:.2f} ms', flush=True)
                else:
                    print(f'  A bench {dtype} L={L} {name}: {row["status"]}', flush=True)
                jdump(rows, out / 'benchmark.json')
            del q, k, v, dO; free_mem(dev)
    jdump(rows, out / 'benchmark.json')
    return rows


def run_part_a(cfg, dev, out_root):
    out = out_root / 'part_a'; out.mkdir(parents=True, exist_ok=True)
    times = {}
    for name, fn in [('correctness', run_correctness), ('tile_sweep', run_tile_sweep), ('causality', run_causality),
                     ('edge_cases', run_edge_cases), ('benchmark', run_benchmark)]:
        t = time.time()
        try:
            fn(cfg, dev, out)
        except Exception:
            tb = traceback.format_exc(); print(tb)
            jdump(dict(error=tb), out / f'{name}_error.json')
        times[name] = time.time() - t
        jdump(times, out / 'stage_times.json')
    return times
