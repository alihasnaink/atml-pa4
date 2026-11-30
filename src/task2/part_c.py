"""Part C (C1-C5): KV-cache memory of Qwen2.5-1.5B-Instruct on the 180 frozen retrieval prompts."""
from __future__ import annotations

import json, time, traceback

import numpy as np
import torch

from ..common import jdump, sync, reset_peak, free_mem
from .data import encode_case
from .kvcache import (METHODS, QUANT_LAYOUT, model_consts, layer_kv, set_layer_kv, make_cache, prefill, forward,
                      question_scores, build, evaluate_method, cache_len)
from .kvquant import PackedBlock, bytes_fp16, bytes_quant, n_channels, roundtrip_check


def load_model(cfg, dev, revision=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg['model_id'], revision=revision)
    if cfg['mode'] == 'smoke':                                           # tiny random Qwen2, real tokenizer
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(cfg['seed'])
        mcfg = Qwen2Config(vocab_size=len(tok), hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                           num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=8192,
                           tie_word_embeddings=True)
        mcfg._attn_implementation = 'sdpa'
        model = Qwen2ForCausalLM(mcfg).to(dev, getattr(torch, cfg['dtype'])).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(cfg['model_id'], revision=revision,
                                                     torch_dtype=getattr(torch, cfg['dtype']),
                                                     attn_implementation=cfg['attn_implementation']).to(dev).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = tuple(eos if isinstance(eos, (list, tuple)) else [eos]) if eos is not None else (tok.eos_token_id,)
    return model, tok, eos_ids


def _kl(ref, x):
    lr, lx = torch.log_softmax(ref.float(), -1), torch.log_softmax(x.float(), -1)
    return (lr.exp() * (lr - lx)).sum(-1)


@torch.no_grad()
def run_validation(model, tok, cases, cfg, dev, eos_ids, out):
    """C1: full forward vs split prefill (+ chunked suffix, + token-by-token decode) logits; 100% retention
    through the cache-editing path vs ordinary generate(); finiteness."""
    rows = []
    by_id = {c['id']: c for c in cases}
    mc = model_consts(model)
    for cid in cfg['c_validate_ids']:
        if cid not in by_id:
            continue
        enc = encode_case(tok, by_id[cid]); ids, Lc, S, ans = enc['ids'], enc['n_context'], enc['n_suffix'], enc['answer_ids']
        n = len(ans)
        full = model(input_ids=torch.as_tensor([ids + ans[:-1]], device=dev), logits_to_keep=n).logits[0].float()
        cache = prefill(model, ids[:Lc], dev)
        chunk = forward(model, cache, ids[Lc:] + ans[:-1], Lc, Lc, dev, all_logits=True)[S - 1:]
        cache = prefill(model, ids[:Lc], dev)
        steps = [forward(model, cache, ids[Lc:], Lc, Lc, dev)[-1]]
        for i, a in enumerate(ans[:-1]):
            steps.append(forward(model, cache, [a], Lc + S + i, Lc + S + i, dev)[-1])
        steps = torch.stack(steps)
        row = dict(id=cid, Lc=Lc, S=S, n_answer_tokens=n, all_finite=bool(torch.isfinite(full).all() and
                   torch.isfinite(chunk).all() and torch.isfinite(steps).all()))
        for name, x in [('split_chunked', chunk), ('split_stepwise', steps)]:
            row[name] = dict(max_abs_logit_diff=float((x - full).abs().max()), mean_kl=float(_kl(full, x).mean()),
                             argmax_agree=float((x.argmax(-1) == full.argmax(-1)).float().mean()))
        # 100% retention through the gather/position-id path vs ordinary generate()
        cache = prefill(model, ids[:Lc], dev)
        base = [layer_kv(cache, l) for l in range(mc['n_layers'])]
        idx = torch.arange(Lc, device=dev)
        kv = [(k.index_select(2, idx), v.index_select(2, idx)) for k, v in base]
        info = dict(phys=Lc, qlen=None)
        res, _ = evaluate_method(model, tok, 'fp16', kv, info, enc, cfg, dev, None, eos_ids)
        gen = model.generate(input_ids=torch.as_tensor([ids], device=dev), attention_mask=torch.ones(1, len(ids), device=dev, dtype=torch.long),
                             do_sample=False, max_new_tokens=cfg['c_max_new'], eos_token_id=list(eos_ids),
                             pad_token_id=tok.pad_token_id or eos_ids[0])[0, len(ids):].tolist()
        row['retain_all'] = dict(edited_path_tokens=res['generated_ids'], generate_tokens=gen,
                                 identical=res['generated_ids'] == gen[:len(res['generated_ids'])] and len(gen) >= len(res['generated_ids']),
                                 edited_path_answer=res['prediction'], correct=res['correct'])
        rows.append(row); del cache, base, kv; free_mem(dev)
        print(f'  C1 {cid}: chunked max|dlogit| {row["split_chunked"]["max_abs_logit_diff"]:.3g}, stepwise '
              f'{row["split_stepwise"]["max_abs_logit_diff"]:.3g}, retain-all identical {row["retain_all"]["identical"]}', flush=True)
    jdump(dict(rows=rows, quant_roundtrip=roundtrip_check(dev)), out / 'validation.json')
    return rows


@torch.no_grad()
def run_case(model, tok, case, cfg, dev, eos_ids, want_masks=False):
    mc = model_consts(model)
    enc = encode_case(tok, case); ids, Lc = enc['ids'], enc['n_context']
    suffix = ids[Lc:]
    rec = {k: v for k, v in enc.items() if k not in ('ids',)}
    reset_peak(dev); sync(dev); t = time.perf_counter()
    cache = prefill(model, ids[:Lc], dev)
    sync(dev); rec['prefill_s'] = time.perf_counter() - t
    rec['prefill_peak_alloc_MiB'] = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == 'cuda' else None
    sync(dev); t = time.perf_counter()
    scores = question_scores(model, cache, suffix, Lc, dev, cfg['c_pool_kernel'])
    sync(dev); rec['scoring_s'] = time.perf_counter() - t
    base_cpu = [tuple(x.cpu() for x in layer_kv(cache, l)) for l in range(mc['n_layers'])]
    del cache; free_mem(dev)
    rec['budget_bytes'] = bytes_quant(mc, Lc, cfg['c_bits']); rec['fp16_bytes'] = bytes_fp16(mc, Lc)
    rec['methods'] = {}; masks = {}
    ev = [i for i in enc['evidence_tokens'] if i < Lc]; cd = [i for i in enc['code_tokens'] if i < Lc]
    ref_lp = None
    for method in METHODS:
        base = [(k.to(dev), v.to(dev)) for k, v in base_cpu]
        sync(dev); t = time.perf_counter()
        kv, info = build(method, base, Lc, scores, mc, cfg, dev)
        sync(dev); compress_s = time.perf_counter() - t
        del base; free_mem(dev)
        r, lp = evaluate_method(model, tok, method, kv, info, enc, cfg, dev, ref_lp, eos_ids)
        if method == 'fp16':
            ref_lp = lp
        keep = info.pop('keep_mask', None)
        if keep is not None:
            r['evidence_retained_frac'] = float(keep[:, :, ev].float().mean()) if ev else None
            r['code_retained_frac'] = float(keep[:, :, cd].float().mean()) if cd else None
            r['evidence_retained_frac_by_layer'] = keep[:, :, ev].float().mean((1, 2)).tolist() if ev else None
            if want_masks:
                masks[method] = keep.float().mean((0, 1)).numpy()
        appended = r['shared_decode_component_tokens']
        phys_end = r['physical_cache_tokens_end']
        if method in QUANT_LAYOUT:
            live_end = bytes_quant(mc, Lc + appended, cfg['c_bits'])
        elif method == 'fp16':
            live_end = bytes_fp16(mc, Lc + appended)
        else:
            live_end = info['realized_bytes'] + n_channels(mc) * 2 * appended
        r.update({k: v for k, v in info.items() if k not in ('method',)})
        r.update(compress_s=compress_s, scoring_s=rec['scoring_s'] if method in ('question', 'hybrid') else 0.0,
                 fraction_of_fp16=info['realized_bytes'] / info['fp16_bytes'],
                 within_budget=info['realized_bytes'] <= info['budget_bytes'] if method != 'fp16' else None,
                 live_cache_bytes_end=live_end, decode_component_bytes=live_end - info['realized_bytes'],
                 dequantized_fp16_working_bytes=n_channels(mc) * 2 * phys_end,
                 physical_tokens_compressed=info['phys'])
        rec['methods'][method] = r
        del kv; free_mem(dev)
    if want_masks:
        masks['question_scores_mean'] = scores.mean((0, 1)).numpy()
        a = max(0, (min(ev) if ev else Lc // 2) - 24); b = min(Lc, (max(ev) if ev else Lc // 2) + 24)
        masks['_qual'] = dict(
            id=enc['id'], code=enc['code'], evidence_text=case['evidence_text'], window=[a, b],
            evidence_tokens=ev, code_tokens=cd,
            tokens=[tok.decode([t]) for t in ids[a:b]],
            retained_frac={m: [round(float(x), 3) for x in masks[m][a:b]] for m in ('sink_recent', 'question', 'hybrid') if m in masks},
            generations={m: rec['methods'][m]['generation'] for m in METHODS},
            correct={m: rec['methods'][m]['correct'] for m in METHODS})
    return rec, masks


def run_cases(model, tok, cases, cfg, dev, eos_ids, out):
    path = out / 'cases.jsonl'
    done = set()
    if path.exists():
        done = {json.loads(l)['id'] for l in path.read_text().splitlines() if l.strip()}
    qual = set(cfg['c_qual_ids'])
    (out / 'qualitative').mkdir(parents=True, exist_ok=True)
    failed = []
    for i, case in enumerate(cases):
        if case['id'] in done:
            continue
        t = time.time()
        try:
            rec, masks = run_case(model, tok, case, cfg, dev, eos_ids, want_masks=case['id'] in qual)
            if masks:
                jdump(masks.pop('_qual'), out / 'qualitative' / f'{case["id"]}.json')
                np.savez_compressed(out / 'qualitative' / f'{case["id"]}_masks.npz', **masks)
            with open(path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            ok = {m: int(rec['methods'][m]['correct']) for m in METHODS}
            print(f'  C [{i + 1}/{len(cases)}] {case["id"]} Lc={rec["n_context"]} {time.time() - t:.1f}s correct {ok}', flush=True)
        except Exception:
            tb = traceback.format_exc(); print(tb, flush=True); failed.append(case['id'])
            with open(out / 'case_errors.jsonl', 'a') as f:
                f.write(json.dumps(dict(id=case['id'], error=tb)) + '\n')
            free_mem(dev)
    return failed


@torch.no_grad()
def run_systems(model, tok, cases, cfg, dev, out):
    """C5 packed-cache benchmark: pack (quantize+pack) and unpack+dequantize time, serialized bytes, and the
    decode-step latency with unpacking vs an FP16 cache at matched shapes, for batch sizes and lengths."""
    mc = model_consts(model)
    Lmax = max(cfg['c_bench_lengths'])
    ids = []
    for c in sorted(cases, key=lambda c: -c['target_tokens']):
        e = encode_case(tok, c); ids += e['ids'][:e['n_context']]
        if len(ids) >= Lmax:
            break
    ids = ids[:Lmax]
    cache = prefill(model, ids, dev)
    base = [tuple(x.clone() for x in layer_kv(cache, l)) for l in range(mc['n_layers'])]
    del cache; free_mem(dev)
    W, R = cfg['c_bench_warmup'], cfg['c_bench_reps']

    def timeit(fn):
        for _ in range(W):
            fn()
        ts = []
        for _ in range(R):
            sync(dev); t = time.perf_counter(); fn(); sync(dev); ts.append((time.perf_counter() - t) * 1e3)
        return dict(mean_ms=float(np.mean(ts)), std_ms=float(np.std(ts)), reps=R, warmup=W)

    rows = []
    layouts = [('int4_token', 4, 'token', 'token'), ('int4_kivi', 4, 'channel', 'token'), ('int2_kivi', 2, 'channel', 'token')]
    for L in cfg['c_bench_lengths']:
        if L > len(ids):
            continue
        for B in cfg['c_bench_batches']:
            kvB = [(k[:, :, :L].expand(B, -1, -1, -1).contiguous(), v[:, :, :L].expand(B, -1, -1, -1).contiguous()) for k, v in base]
            H, dh = kvB[0][0].shape[1], kvB[0][0].shape[-1]
            tok_in = torch.full((B, 1), ids[-1], device=dev, dtype=torch.long)
            pos = torch.full((B, 1), L, device=dev, dtype=torch.long); cp = torch.tensor([L], device=dev)

            # The cache object is built once (outside the timer); each timed step installs the layer tensors by
            # reference, runs one decode step (which includes Hugging Face's per-step concatenation, the same for
            # every layout) and crops back to L.
            cache = make_cache(kvB)

            def step(kv):
                for l, (k, v) in enumerate(kv):
                    set_layer_kv(cache, l, k, v)
                out = model(input_ids=tok_in, past_key_values=cache, position_ids=pos, cache_position=cp, use_cache=True).logits
                cache.crop(L)
                return out
            try:
                fp16_step = timeit(lambda: step(kvB))
            except torch.cuda.OutOfMemoryError:
                rows.append(dict(L=L, B=B, layout='fp16', status='oom')); free_mem(dev); continue
            rows.append(dict(L=L, B=B, layout='fp16', serialized_bytes=bytes_fp16(mc, L) * B, decode_step=fp16_step, status='ok'))
            for name, bits, lk, lv in layouts:
                flat = [(k.reshape(B * H, L, dh), v.reshape(B * H, L, dh)) for k, v in kvB]
                packed = [(PackedBlock(k, bits, lk), PackedBlock(v, bits, lv)) for k, v in flat]
                nbytes = sum(a.nbytes() + b.nbytes() for a, b in packed)

                def deq():
                    return [(a.dequantize().view(B, H, L, dh), b.dequantize().view(B, H, L, dh)) for a, b in packed]
                row = dict(L=L, B=B, layout=name, bits=bits, serialized_bytes=nbytes, fp16_bytes=bytes_fp16(mc, L) * B,
                           formula_bytes=bytes_quant(mc, L, bits) * B,
                           pack=timeit(lambda: [(PackedBlock(k, bits, lk), PackedBlock(v, bits, lv)) for k, v in flat]),
                           unpack_dequant=timeit(deq),
                           decode_step_with_unpack=timeit(lambda: step(deq())), status='ok')
                row['decode_step_fp16_ms'] = fp16_step['mean_ms']
                rows.append(row); del packed, flat; free_mem(dev)
                print(f'  C5 L={L} B={B} {name}: pack {row["pack"]["mean_ms"]:.1f} ms, unpack {row["unpack_dequant"]["mean_ms"]:.1f} ms, '
                      f'step+unpack {row["decode_step_with_unpack"]["mean_ms"]:.1f} vs fp16 {fp16_step["mean_ms"]:.1f} ms', flush=True)
            del kvB, cache; free_mem(dev)
    jdump(rows, out / 'systems_benchmark.json')
    return rows


def run_part_c(cfg, dev, out_root, cases, revision=None):
    out = out_root / 'part_c'; out.mkdir(parents=True, exist_ok=True)
    times = {}
    t = time.time(); model, tok, eos_ids = load_model(cfg, dev, revision); times['load_s'] = time.time() - t
    mc = model_consts(model)
    jdump(dict(model_id=cfg['model_id'], revision=revision, dtype=cfg['dtype'], attn=cfg['attn_implementation'],
               eos_ids=list(eos_ids), consts=mc, n_channels=n_channels(mc),
               weights_MiB=torch.cuda.memory_allocated(dev) / 2**20 if dev.type == 'cuda' else None,
               chat_template_first_case=tok.apply_chat_template([{'role': 'user', 'content': '<USER_TEXT>'}],
                                                                tokenize=False, add_generation_prompt=True)),
          out / 'model_info.json')
    failed = []
    for name, fn in [('validation', lambda: run_validation(model, tok, cases, cfg, dev, eos_ids, out)),
                     ('cases', lambda: failed.extend(run_cases(model, tok, cases, cfg, dev, eos_ids, out))),
                     ('systems', lambda: run_systems(model, tok, cases, cfg, dev, out))]:
        t = time.time()
        try:
            fn()
        except Exception:
            tb = traceback.format_exc(); print(tb, flush=True)
            jdump(dict(error=tb), out / f'{name}_error.json')
        times[f'{name}_s'] = time.time() - t
        jdump(dict(times=times, failed_cases=failed), out / 'part_c_done.json')
    del model; free_mem(dev)
    return failed
