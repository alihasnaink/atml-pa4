"""Task 3 stages (each resumable; finished outputs are skipped on a re-run):

  validate    sampler toy tests (CPU) + real-model cache/prefill/padding checks + tokenizer agreement
  post_train  merge + merged/unmerged check, own banks (pure target, exact speculative, each student),
              common-prefix alignment of every draft on every bank, standalone answer quality
  bench       isolated decode costs, primary EOS-aware speculative benchmark (all drafts x gamma x repetition,
              adjacent target-only), fixed-64 throughput diagnostic, unmerged-adapter timing

  python -m pa4.task3.run --stage bench --data-repo D --out OUT --ckpt CKPT --mode full --device cuda:0"""
from __future__ import annotations

import argparse, time
from pathlib import Path

import torch

from ..common import jdump, seed_everything, free_mem, alloc_mib
from .config import default_config, draft_names, student_bank, PURE_TARGET_BANK
from . import data as D
from . import banks as BK
from . import bench as BE
from .models import (load_model, load_tokenizers, eos_ids_of, generation_config_record, load_draft_variant,
                     merge_and_save, merged_dir, adapter_path, param_counts)
from .validate import toy_tests, real_model_checks


def _setup(cfg, data_repo):
    revs = D.revisions(data_repo)
    smoke = cfg['mode'] == 'smoke'
    prompts = D.load_test_prompts(data_repo, smoke, cfg['test_limit'])
    tok_t, tok_d = load_tokenizers(cfg, revs)
    return revs, prompts, tok_t, tok_d


def dev_is_cuda(model):
    return next(model.parameters()).device.type == 'cuda'


def supplied_bank_records(cfg, data_repo, out, prompts, target, draft, tok, eos_ids):
    """The supplied teacher/original-draft banks. In smoke/quick mode only (no setup_data run), a substitute
    with the same seeds/positions is sampled with this task's batched sampler and labelled as such."""
    ids = [p['id'] for p in prompts]
    if not D.bank_path(data_repo).exists() and cfg['mode'] == 'full' and dev_is_cuda(target):
        import subprocess, sys
        print('supplied prefix banks missing: running setup_data.py --prefix-banks now', flush=True)
        subprocess.run([sys.executable, '-u', 'scripts/setup_data.py', '--prefix-banks'], cwd=str(data_repo))
    if D.bank_path(data_repo).exists():
        return BK.load_supplied(data_repo, ids), 'setup_data.py --prefix-banks'
    print('WARNING: using a SUBSTITUTE for the supplied prefix banks', flush=True)
    recs = []
    for which, m in (('teacher', target), ('original_draft', draft)):
        recs += BK.generate_sampled_bank(m, which, prompts, tok, eos_ids, cfg, out)
    return recs, 'SUBSTITUTE (setup_data banks unavailable): own batched sampler, same seeds and positions'


def stage_validate(cfg, data_repo, out, dev):
    vd = out / 'validation'; vd.mkdir(parents=True, exist_ok=True)
    if not (vd / 'sampler_toy_tests.json').exists():
        toy_tests(cfg, vd)
    if (vd / 'sampler_real_model_checks.json').exists():
        return
    revs, prompts, tok_t, tok_d = _setup(cfg, data_repo)
    target = load_model(cfg, 'target', dev, revs.get('model_target'))
    draft = load_model(cfg, 'draft', dev, revs.get('model_draft'))
    eos_ids = eos_ids_of(target, tok_t)
    train = D.load_train_prompts(data_repo, cfg['mode'] == 'smoke')
    texts = [p['text'] for p in prompts] + [p['text'] for p in train['math'][:20] + train['short'][:20]]
    agree = D.tokenizer_agreement(tok_t, tok_d, texts)
    gcfg = dict(target=generation_config_record(target), draft=generation_config_record(draft))
    jdump(dict(tokenizer_agreement=agree, generation_configs=gcfg, eos_ids=eos_ids,
               target_params=dict(backbone_params=param_counts(target, cfg)['backbone_params']),
               draft_params=param_counts(draft, cfg)), vd / 'models_and_tokenizers.json')
    assert agree['ok'], agree
    sel = [p for p in prompts if p['domain'] == 'math'][:2] + [p for p in prompts if p['domain'] != 'math'][:2]
    enc = [D.encode_prompt(tok_t, p['text']) for p in sel]
    real_model_checks(target, draft, tok_t, enc, eos_ids, dev, vd, gammas=cfg['gammas'],
                      max_new=min(48, cfg['speed_cap']), seed=cfg['seed'])


def stage_post_train(cfg, data_repo, out, ckpt, dev):
    revs, prompts, tok, _ = _setup(cfg, data_repo)
    by_id = {p['id']: p for p in prompts}
    target = load_model(cfg, 'target', dev, revs.get('model_target'))
    eos_ids = eos_ids_of(target, tok)
    md = out / 'merge'; md.mkdir(parents=True, exist_ok=True)
    runs = [n for n in draft_names() if n != 'original' and adapter_path(ckpt, n).exists()]
    missing = [n for n in draft_names() if n != 'original' and n not in runs]
    if missing:
        print('WARNING: missing adapters (runs failed or not finished):', missing, flush=True)
    enc_check = [D.encode_prompt(tok, p['text']) for p in prompts[:4] + prompts[-4:]]
    for n in runs:
        rec = md / f'{n}.json'
        if rec.exists() and merged_dir(ckpt, n).exists() and rec.stat().st_mtime >= adapter_path(ckpt, n).stat().st_mtime:
            continue
        merged, info = merge_and_save(cfg, n, dev, revs, ckpt)
        unmerged, _ = load_draft_variant(cfg, n, dev, revs, ckpt, merged=False)
        chk = BE.merge_check(merged, unmerged, enc_check, dev)
        jdump(dict(run=n, **info, **chk), md / f'{n}.json')
        print('merge', n, info, chk, flush=True)
        del merged, unmerged; free_mem(dev)
    drafts = {'original': load_draft_variant(cfg, 'original', dev, revs, ckpt)[0]}
    for n in runs:
        drafts[n] = load_draft_variant(cfg, n, dev, revs, ckpt)[0]
    # ---- banks ----
    supplied, src = supplied_bank_records(cfg, data_repo, out, prompts, target, drafts['original'], tok, eos_ids)
    own = BK.generate_sampled_bank(target, PURE_TARGET_BANK, prompts, tok, eos_ids, cfg, out)
    own += BK.generate_spec_bank(target, drafts['original'], prompts, tok, eos_ids, cfg, out, dev)
    for n in runs:
        own += BK.generate_sampled_bank(drafts[n], student_bank(n), prompts, tok, eos_ids, cfg, out)
    jdump(dict(supplied_source=src, supplied_banks=sorted({r['bank'] for r in supplied}),
               own_banks=sorted({r['bank'] for r in own}), producing_checkpoints={
                   student_bank(n): str(merged_dir(ckpt, n)) for n in runs},
               n_records={b: sum(r['bank'] == b for r in supplied + own) for b in
                          sorted({r['bank'] for r in supplied + own})}),
          out / 'banks' / 'banks_manifest.json')
    # ---- alignment ----
    if not (out / 'alignment' / 'alignment_positions.csv.gz').exists():
        BK.evaluate_banks(supplied + own, target, drafts, tok, by_id, dev, out, cfg['n_disagreements'])
    # ---- standalone quality ----
    qd = out / 'quality'; qd.mkdir(parents=True, exist_ok=True)
    BE.standalone_quality(target, 'target', prompts, tok, eos_ids, cfg, qd / 'quality_target.jsonl.gz')
    for n, m in drafts.items():
        BE.standalone_quality(m, n, prompts, tok, eos_ids, cfg, qd / f'quality_{n}.jsonl.gz')


def stage_bench(cfg, data_repo, out, ckpt, dev):
    revs, prompts, tok, _ = _setup(cfg, data_repo)
    bd = out / 'bench'; bd.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    target = load_model(cfg, 'target', dev, revs.get('model_target'))
    load_s = {'target': time.perf_counter() - t}
    eos_ids = eos_ids_of(target, tok)
    static_target = alloc_mib(dev)
    tR = BE.HFRunner(target, cfg['temperature'])
    enc = [D.encode_prompt(tok, p['text']) for p in prompts]
    names = [n for n in draft_names() if n == 'original' or adapter_path(ckpt, n).exists()]
    # ---- isolated decode costs (original draft, merged and unmerged adapter) ----
    if not (bd / 'microbench.json').exists():
        orig, _ = load_draft_variant(cfg, 'original', dev, revs, ckpt)
        models = {'target': (target, False), 'draft_original': (orig, False)}
        un = cfg['unmerged_draft']
        if un in names:
            models['draft_merged_' + un] = (load_draft_variant(cfg, un, dev, revs, ckpt)[0], False)
            models['draft_unmerged_' + un] = (load_draft_variant(cfg, un, dev, revs, ckpt, merged=False)[0], True)
        rows = BE.microbench(models, enc[0], cfg, dev, cfg['gammas'])
        jdump(dict(rows=rows, ratios=BE.cost_ratios(rows, cfg['gammas']), static_target_mib=static_target),
              bd / 'microbench.json')
        del models, orig; free_mem(dev)
    # ---- primary EOS-aware benchmark and fixed-64 diagnostic ----
    math_idx = [i for i, p in enumerate(prompts) if p['domain'] == 'math'][:cfg['fixed64_n_math']]
    jobs = [('primary', d, g, r) for d, g, r in BE.condition_order(names, cfg['gammas'], cfg['reps'])]
    jobs += [('fixed64', d, g, r) for d, g, r in BE.condition_order(names, cfg['gammas'], cfg['fixed64_reps'])]
    cur, dR, dm = None, None, None
    t0 = time.time()
    for tag, d, g, r in jobs:
        path = bd / f'{tag}_{d}_g{g}_r{r}.jsonl.gz'
        if path.exists():
            continue
        if cur != d:
            dR = dm = None; free_mem(dev)
            t = time.perf_counter()
            dm, info = load_draft_variant(cfg, d, dev, revs, ckpt)
            load_s[d] = time.perf_counter() - t
            dR = BE.HFRunner(dm, cfg['temperature']); cur = d
        if tag == 'primary':
            BE.bench_condition(tR, dR, prompts, enc, d, g, r, cfg, dev, eos_ids, path, cfg['speed_cap'], tag=tag)
        else:
            BE.bench_condition(tR, dR, [prompts[i] for i in math_idx], [enc[i] for i in math_idx], d, g, r, cfg, dev,
                               eos_ids, path, 64 if cfg['mode'] != 'smoke' else cfg['speed_cap'], ignore_eos=True,
                               tag=tag)
        print(f'bench {tag} {d} gamma={g} rep={r} done ({time.time() - t0:.0f}s)', flush=True)
    dR = dm = None; free_mem(dev)
    # ---- unmerged adapter wrapper overhead (same prompts and seeds as its merged counterpart) ----
    un = cfg['unmerged_draft']
    if un in names:
        sub = []
        for dom in ('math', 'familiar', 'shifted'):
            sub += [i for i, p in enumerate(prompts) if p['domain'] == dom][:cfg['unmerged_n_per_domain']]
        for variant, merged in (('merged', True), ('unmerged', False)):
            path = bd / f'adapter_{variant}_{un}_g{cfg["unmerged_gamma"]}.jsonl.gz'
            if path.exists():
                continue
            dm, _ = load_draft_variant(cfg, un, dev, revs, ckpt, merged=merged)
            dR = BE.HFRunner(dm, cfg['temperature'], amp=not merged)
            BE.bench_condition(tR, dR, [prompts[i] for i in sub], [enc[i] for i in sub], f'{un}_{variant}',
                               cfg['unmerged_gamma'], 0, cfg, dev, eos_ids, path, cfg['speed_cap'],
                               tag='adapter_cmp')
            del dm, dR; free_mem(dev)
    jdump(dict(static_target_mib=static_target, drafts=names, n_prompts=len(prompts),
               model_load_s_this_session=load_s, condition_order=[list(j) for j in jobs]), bd / 'bench_manifest.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['validate', 'post_train', 'bench'])
    ap.add_argument('--data-repo', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--ckpt', required=True); ap.add_argument('--mode', default='full')
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    cfg = default_config(a.mode)
    seed_everything(cfg['seed'])
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    if dev.type == 'cpu':
        torch.set_num_threads(2)
    out, ckpt, data_repo = Path(a.out), Path(a.ckpt), Path(a.data_repo)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if a.stage == 'validate':
        stage_validate(cfg, data_repo, out, dev)
    elif a.stage == 'post_train':
        stage_post_train(cfg, data_repo, out, ckpt, dev)
    else:
        stage_bench(cfg, data_repo, out, ckpt, dev)
    print(f'stage {a.stage} finished in {time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    main()
