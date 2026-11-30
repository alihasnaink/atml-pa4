"""Running one condition: restore the checkpoint, compress, evaluate, save. Failures are recorded and
do not stop the run."""
from __future__ import annotations

import time, traceback

from ..common import jdump, sync, reset_peak, peak_mib, free_mem
from .awq import make_quant_fn
from .evaluation import evaluate
from .layerwise import layerwise
from .pruning import make_prune_fn
from .quant import storage_sparse, storage_24, storage_quant


def do_prune(ws, score, counts, overlap=False):
    log = layerwise(ws, make_prune_fn(score, counts, overlap), stat_source='comp')
    nnz = ws.count_nnz()
    pruned = sum(d['pruned'] for e in log['layers'] for d in e['proj'].values())
    st = storage_24(ws, nnz) if score == 'wanda24' else storage_sparse(ws, nnz)
    return dict(layer_log=log, storage=st, pruned_eligible=pruned,
                target_pruned=None if counts is None else sum(counts.values()))


def do_quant(ws, bits, awq):
    log = layerwise(ws, make_quant_fn(ws, bits, awq), stat_source='dense' if awq else 'comp', want_gram=awq)
    return dict(layer_log=log, storage=storage_quant(ws, log, awq), bits_map={k: bits[k] for k in ws.keys})


def run_condition(ws, name, family, setting, compress, hs_n, extra=None):
    """compress() modifies ws.model in place and returns a dict (may contain 'layer_log', 'storage')."""
    print(f'\n=== {name} ({family}: {setting}) ===', flush=True)
    rec = dict(name=name, family=family, setting=setting, status='started', **(extra or {}))
    try:
        ws.restore()
        sync(ws.dev); reset_peak(ws.dev); t0 = time.perf_counter()
        comp = compress() or {}
        sync(ws.dev)
        rec['compress_time_s'] = time.perf_counter() - t0
        rec['compress_peak_alloc_MiB'] = peak_mib(ws.dev)
        if 'layer_log' in comp:
            jdump(comp.pop('layer_log'), ws.out / 'layer_errors' / f'{name}.json')
        rec.update(comp)
        rec.update(evaluate(ws, name, hs_n))
        rec['status'] = 'ok'
        print(f"  wiki {rec['wikitext2']['ppl']:.3f} | c4 {rec['c4val']['ppl']:.3f} | dev {rec['dev_c4']['ppl']:.3f}"
              f" | HS acc_norm {rec['hellaswag']['acc_norm']:.4f} (n={rec['hellaswag']['n']})"
              f" | sparsity {rec['achieved_sparsity']:.4f} | compress {rec['compress_time_s']:.0f}s", flush=True)
    except Exception:
        rec['status'] = 'failed'; rec['error'] = traceback.format_exc()
        print(rec['error'], flush=True)
    jdump(rec, ws.out / 'conditions' / f'{name}.json')
    ws.results[name] = rec
    free_mem(ws.dev)
    return rec
