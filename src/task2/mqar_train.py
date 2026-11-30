"""Part B (B1-B3): MQAR training, evaluation, test-time mask controls, theoretical costs and the forward-only
inference sweep. Runs inside the notebook or as a separate process on the second GPU:

    python -m pa4.task2.mqar_train --data-repo DIR --out RESULTS/task2 --ckpt DIR --mode full --device cuda:0
"""
from __future__ import annotations

import argparse, json, math, sys, time, traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..common import jdump, seed_everything, sync, reset_peak, free_mem
from .config import B_RUNS, B3_PREDICTION, default_config, run_name
from .data import load_mqar_split, train_stream
from .mqar_model import MQARModel, n_params, operator_checks, localdil_allow, window_allow


def lr_at(cfg, step):
    """Linear warmup to the peak over b_warmup updates, then linear decay to b_final_lr_frac of the peak."""
    if step < cfg['b_warmup']:
        return (step + 1) / cfg['b_warmup']
    frac = (step - cfg['b_warmup']) / max(1, cfg['b_updates'] - cfg['b_warmup'])
    return 1.0 - (1.0 - cfg['b_final_lr_frac']) * frac


def query_loss(logits, qpos, ans):
    """Cross-entropy at the marked query positions only (value IDs 128..191 -> classes 0..63)."""
    lq = torch.gather(logits, 1, qpos[..., None].expand(-1, -1, logits.shape[-1]))
    return F.cross_entropy(lq.reshape(-1, lq.shape[-1]), (ans - 128).reshape(-1))


@torch.no_grad()
def evaluate(model, cells, dev, bs):
    """{(K, regime): bool [N, K] correctness at every supervised query}."""
    model.eval(); out = {}
    for c, a in cells.items():
        res = []
        for i in range(0, len(a['tokens']), bs):
            tok = torch.as_tensor(a['tokens'][i:i + bs], device=dev)
            qp = torch.as_tensor(a['qpos'][i:i + bs], device=dev)
            logits = model(tok)
            pred = torch.gather(logits, 1, qp[..., None].expand(-1, -1, logits.shape[-1])).argmax(-1) + 128
            res.append((pred.cpu().numpy() == a['ans'][i:i + bs]))
        out[c] = np.concatenate(res)
    model.train()
    return out


def summarize(correct, cells, bins):
    s = {}
    for (k, regime), ok in correct.items():
        d = cells[(k, regime)]['dist']
        row = dict(acc=float(ok.mean()), n_queries=int(ok.size))
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (d >= lo) & (d < hi)
            row[f'bin_{lo}_{hi}'] = dict(acc=float(ok[m].mean()) if m.any() else None, n=int(m.sum()))
        s[f'K{k}_{regime}'] = row
    return s


def train_run(cfg, arch, k, regime, seed, stream, dev_cells, test_cells, dev, ckpt_dir):
    seed_everything(seed)
    model = MQARModel(cfg, arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['b_lr'], weight_decay=cfg['b_wd'])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(cfg, s))
    bs, curve, dev_curve, losses = cfg['b_bs'], [], [], []
    reset_peak(dev); t0 = time.time(); nonfinite = 0
    for step in range(cfg['b_updates']):
        sl = slice(step * bs, (step + 1) * bs)
        tok = torch.as_tensor(stream['tokens'][sl].astype(np.int64), device=dev)
        qp = torch.as_tensor(stream['qpos'][sl].astype(np.int64), device=dev)
        ans = torch.as_tensor(stream['ans'][sl].astype(np.int64), device=dev)
        loss = query_loss(model(tok), qp, ans)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['b_clip'])
        if not torch.isfinite(loss):
            nonfinite += 1
        opt.step(); sched.step()
        losses.append(float(loss.detach()))
        if (step + 1) % cfg['b_log_every'] == 0:
            curve.append(dict(update=step + 1, train_loss=float(np.mean(losses[-cfg['b_log_every']:])),
                              grad_norm=float(gn), lr=sched.get_last_lr()[0]))
        if (step + 1) in cfg['b_eval_at']:
            dc = evaluate(model, dev_cells, dev, cfg['b_eval_bs'])
            dev_curve.append(dict(update=step + 1, **{f'K{c[0]}_{c[1]}': float(v.mean()) for c, v in dc.items()}))
            print(f'    {arch} K{k} {regime} seed {seed} upd {step + 1}: loss {curve[-1]["train_loss"] if curve else float("nan"):.3f}, '
                  f'dev K{k}_{regime} {dev_curve[-1].get(f"K{k}_{regime}", float("nan")):.3f}', flush=True)
    sync(dev); train_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == 'cuda' else None
    name = run_name(arch, k, regime)
    torch.save(model.state_dict(), Path(ckpt_dir) / f'{name}_seed{seed}.pt')
    t1 = time.time(); correct = evaluate(model, test_cells, dev, cfg['b_eval_bs']); eval_s = time.time() - t1
    return model, dict(name=name, arch=arch, K=k, train_regime=regime, seed=seed, params=n_params(model),
                       train_s=train_s, s_per_update=train_s / cfg['b_updates'], test_eval_s=eval_s,
                       peak_train_alloc_MiB=peak, nonfinite_losses=nonfinite, curve=curve, dev_curve=dev_curve,
                       final_train_loss=curve[-1]['train_loss'] if curve else None), correct


def save_correct(path, correct):
    np.savez_compressed(path, **{f'K{c[0]}_{c[1]}': v for c, v in correct.items()})


# ---- theoretical costs -----------------------------------------------------------------------------------
def theoretical_costs(cfg, T=None):
    """Attended (query, key) pairs per head and layer, accessible positions per query, persistent state per
    layer, and the 2-layer receptive field at sequence length T (FP32 = 4 bytes, FP16 = 2 bytes)."""
    T = T or cfg['b_T']; H, dh, W = cfg['b_heads'], cfg['b_d'] // cfg['b_heads'], cfg['b_window']
    dev = torch.device('cpu')
    dense = torch.ones(T, T, dtype=torch.bool).tril(); win = window_allow(T, W, dev)
    ld = localdil_allow(T, H, W, cfg['b_dil_step'], cfg['b_dil_n'], dev)
    dil_offsets = sorted({cfg['b_dil_step'] * i for i in range(cfg['b_dil_n'])})
    loc_offsets = list(range(W))
    r1 = sorted(set(loc_offsets) | set(dil_offsets))
    r2 = sorted({a + b for a in r1 for b in r1 if a + b < T})
    kv = lambda n_pos, b: 2 * n_pos * H * dh * b                       # K and V cache, one layer
    lin_state = H * (dh * dh + dh)
    out = {
        'T': T,
        'dense': dict(pairs_per_head=int(dense.sum()), max_positions_per_query=T,
                      persistent_state='KV cache grows with T', kv_bytes_fp16_per_layer=kv(T, 2),
                      receptive_field_2layer=T - 1),
        'window': dict(pairs_per_head=int(win.sum()), max_positions_per_query=W, kv_bytes_fp16_per_layer=kv(W, 2),
                       receptive_field_2layer=2 * (W - 1)),
        'localdil': dict(pairs_per_head_local=int(ld[0].sum()), pairs_per_head_dilated=int(ld[-1].sum()),
                         pairs_all_heads=int(ld.sum()), max_positions_per_query=W,
                         kv_buffer_positions_needed=max(W, dil_offsets[-1] + 1),
                         kv_bytes_fp16_per_layer=kv(max(W, dil_offsets[-1] + 1), 2),
                         one_layer_offsets=len(r1), two_layer_offsets=len(r2),
                         two_layer_offsets_missing_below_T=[o for o in range(T) if o not in set(r2)][:50]),
        'linear': dict(pairs_per_head=0, state_floats_per_layer=lin_state, state_bytes_fp32_per_layer=4 * lin_state,
                       note='per head: S (dh x dh) + z (dh); independent of T'),
        'delta': dict(pairs_per_head=0, state_floats_per_layer=H * dh * dh, state_bytes_fp32_per_layer=4 * H * dh * dh,
                      state_vs_linear=(H * dh * dh) / lin_state,
                      note='per head: S (dh x dh); no normaliser z, so 3% smaller than the linear comparator'),
    }
    return out


def reachability(cfg, cells):
    """Per test cell, the fraction of queries whose value token (source+1) lies at an offset a 2-layer model of
    each sparse architecture can reach, and the fraction a single attention hop can reach."""
    W = cfg['b_window']; T = cfg['b_T']
    dil = {cfg['b_dil_step'] * i for i in range(cfg['b_dil_n'])}
    r1 = {'window': set(range(W)), 'localdil': set(range(W)) | dil}
    r2 = {a: {x + y for x in s for y in s} for a, s in r1.items()}
    out = {}
    for (k, regime), a in cells.items():
        off = (a['qpos'] - (a['src'] + 1)).ravel()
        out[f'K{k}_{regime}'] = {f'{arch}_{hops}': float(np.isin(off, list(r[arch])).mean())
                                 for arch in r1 for hops, r in [('1hop', r1), ('2layer', r2)]}
    return out


# ---- forward-only inference sweep ---------------------------------------------------------------------------
@torch.no_grad()
def inference_sweep(cfg, dev, out):
    rows = []
    B, d = cfg['b_sweep_B'], cfg['b_d']
    variants = [('dense', 'sdpa is_causal (no mask tensor)', None), ('window', 'SDPA + dense bool mask [T,T]', None),
                ('localdil', 'SDPA + dense bool mask [H,T,T]', None),
                ('linear', 'chunked recurrence (chunk 64), O(T) state', 'chunked'),
                ('linear', 'masked quadratic phi(Q)phi(K)^T (training form), [B,H,T,T]', 'quadratic'),
                ('delta', 'chunked delta rule (chunk b_delta_chunk), O(T) state', None)]
    for T in cfg['b_sweep_T']:
        g = torch.Generator().manual_seed(cfg['seed'] + T)
        x = torch.randn(B, T, d, generator=g).to(dev)
        for arch, impl, form in variants:
            torch.manual_seed(cfg['seed'])
            m = MQARModel(cfg, arch, max_T=max(cfg['b_sweep_T'])).to(dev).eval()
            if form:
                m.set_linear_form(form)
            mask_bytes = {'window': T * T, 'localdil': cfg['b_heads'] * T * T}.get(arch, 0)
            if form == 'quadratic':
                mask_bytes = B * cfg['b_heads'] * T * T * 4
            row = dict(T=T, arch=arch, impl=impl, B=B, materialised_mask_or_score_bytes=mask_bytes)
            try:
                free_mem(dev); base = torch.cuda.memory_allocated(dev) if dev.type == 'cuda' else 0
                reset_peak(dev); m.forward_embeddings(x); sync(dev)
                if dev.type == 'cuda':
                    row['peak_alloc_above_inputs_MiB'] = (torch.cuda.max_memory_allocated(dev) - base) / 2**20
                for _ in range(cfg['b_sweep_warmup']):
                    m.forward_embeddings(x)
                ts = []
                for _ in range(cfg['b_sweep_reps']):
                    sync(dev); t = time.perf_counter(); m.forward_embeddings(x); sync(dev)
                    ts.append((time.perf_counter() - t) * 1e3)
                row.update(status='ok', mean_ms=float(np.mean(ts)), std_ms=float(np.std(ts)), reps=len(ts),
                           warmup=cfg['b_sweep_warmup'])
            except torch.cuda.OutOfMemoryError:
                row['status'] = 'oom'
            except Exception as e:
                row.update(status='error', reason=f'{type(e).__name__}: {str(e)[:200]}')
            rows.append(row); del m; free_mem(dev)
            print(f'  B sweep T={T} {arch} ({form or "-"}): {row["status"]} {row.get("mean_ms", float("nan")):.2f} ms', flush=True)
    jdump(rows, out / 'inference_sweep.json')
    return rows


# ---- orchestration ---------------------------------------------------------------------------------------------
def run_part_b(cfg, data_repo, out_root, dev, ckpt_dir):
    out = Path(out_root) / 'part_b'
    for sub in ('runs', 'per_query'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    times = {}
    t = time.time()
    chk = operator_checks(cfg, dev); jdump(chk, out / 'operator_checks.json')
    assert chk['all_ok'], chk
    test_cells = load_mqar_split(data_repo, 'test', cfg['b_test_per_cell'])
    dev_cells = load_mqar_split(data_repo, 'development', cfg['b_dev_per_cell'])
    jdump(dict(test={f'K{c[0]}_{c[1]}': list(a['ids'][[0, -1]]) + [len(a['ids'])] for c, a in test_cells.items()},
               development={f'K{c[0]}_{c[1]}': list(a['ids'][[0, -1]]) + [len(a['ids'])] for c, a in dev_cells.items()},
               train_stream='make_example("train", K, regime, index) for index in [0, b_updates*b_bs), same for every seed'),
          out / 'data_selection.json')
    n = cfg['b_updates'] * cfg['b_bs']
    streams = {}
    for (k, regime) in sorted({(k, r) for _, k, r in B_RUNS}):
        streams[(k, regime)] = train_stream(data_repo, Path(ckpt_dir) / 'streams', k, regime, n, cfg['b_gen_workers'])
        print(f'  stream K{k} {regime}: {len(streams[(k, regime)]["tokens"])} examples', flush=True)
    times['setup_s'] = time.time() - t
    jdump(theoretical_costs(cfg), out / 'theoretical_costs.json')
    jdump(reachability(cfg, test_cells), out / 'reachability.json')
    jdump(dict(prediction=B3_PREDICTION, comparator='linear_K16_mixed', written_at=time.strftime('%Y-%m-%d %H:%M:%S'),
               selection_rule='no development selection: the final update-4500 checkpoint, as for every model; '
                              'development accuracy is only recorded as a learning curve',
               design_choice='delta-rule linear attention; chosen before training (motivated by the expected '
                             'interference of additive linear-attention memory at K=16)'),
          out / 'B3_prediction.json')
    failed = []; t_train = time.time()
    for arch, k, regime in B_RUNS:
        for seed in cfg['seeds']:
            name = run_name(arch, k, regime); tag = f'{name}_seed{seed}'
            if (out / 'runs' / f'{tag}.json').exists():
                continue
            t = time.time()
            try:
                model, rec, correct = train_run(cfg, arch, k, regime, seed, streams[(k, regime)], dev_cells,
                                                test_cells, dev, ckpt_dir)
                rec['test'] = summarize(correct, test_cells, cfg['b_dist_bins'])
                save_correct(out / 'per_query' / f'{tag}.npz', correct)
                if arch == 'dense':                                  # test-time-only controls
                    rec['test_time_controls'] = {}
                    for label, kw in [('window', dict(mask='window'))] + [(f'top{kk}', dict(topk=kk)) for kk in cfg['b_topk']]:
                        model.set_test_control(**kw)
                        c2 = evaluate(model, test_cells, dev, cfg['b_eval_bs'])
                        rec['test_time_controls'][label] = summarize(c2, test_cells, cfg['b_dist_bins'])
                        save_correct(out / 'per_query' / f'{tag}__test_{label}.npz', c2)
                    model.set_test_control()
                rec['status'] = 'ok'
                print(f'  B {tag}: {time.time() - t:.0f}s, test K{k}_mixed acc {rec["test"][f"K{k}_mixed"]["acc"]:.3f}', flush=True)
                del model
            except Exception:
                rec = dict(name=name, seed=seed, status='failed', error=traceback.format_exc())
                failed.append(tag); print(rec['error'], flush=True)
            jdump(rec, out / 'runs' / f'{tag}.json'); free_mem(dev)
    times['train_eval_s'] = time.time() - t_train
    t = time.time()
    try:
        inference_sweep(cfg, dev, out)
    except Exception:
        jdump(dict(error=traceback.format_exc()), out / 'inference_sweep_error.json')
    times['sweep_s'] = time.time() - t
    jdump(dict(times=times, failed=failed, finished_at=time.strftime('%Y-%m-%d %H:%M:%S')), out / 'part_b_done.json')
    return failed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-repo', required=True); p.add_argument('--out', required=True)
    p.add_argument('--ckpt', required=True); p.add_argument('--mode', default='full')
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    cfg = default_config(a.mode)
    dev = torch.device(a.device if torch.cuda.is_available() or not a.device.startswith('cuda') else 'cpu')
    print('Part B on', dev, torch.cuda.get_device_name(dev) if dev.type == 'cuda' else '', flush=True)
    failed = run_part_b(cfg, a.data_repo, a.out, dev, a.ckpt)
    print('PART B DONE; failed:', failed, flush=True)


if __name__ == '__main__':
    main()
