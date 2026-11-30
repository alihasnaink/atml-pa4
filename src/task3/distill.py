"""Steps 3-4: off-policy and on-policy forward-KL distillation of LoRA adapters on the 0.5B student.

Objective (both methods): L = (1/|H|) sum_h KL(p_T(.|h) || q_phi(.|h)) over the full common vocabulary, with
h ranging over the supervised response prefixes of the update (soft teacher distribution; the sampled token is
never used as a hard label). Prefixes come from a frozen teacher-rollout pool (off-policy) or from rollouts of
the current student checkpoint (on-policy). Each optimizer update covers exactly `update_tokens` (256)
teacher-scored response tokens: a response that straddles a boundary is split, the tokens before the boundary
are back-propagated and the update is taken, then the remaining tokens are scored with the updated adapters
(the final update may be short). The loss is normalised by the supervised tokens of each update.

Runs as a CLI so that the two GPUs can work in parallel:
  python -m pa4.task3.distill --data-repo D --out OUT --ckpt CKPT --mode full --jobs pool,off:6304,on:6304"""
from __future__ import annotations

import argparse, gzip, json, os, time, zlib
from pathlib import Path

import torch

from ..common import jdump, read_jsonl, seed_everything, sync, reset_peak, peak_mib, free_mem
from .config import default_config, run_name
from . import data as D
from .models import (load_model, load_tokenizers, attach_lora, lora_state, save_adapter, eos_ids_of, amp_ctx,
                     param_counts)
from .sampling import sample_batch


def seed_of(*parts):
    return zlib.crc32('|'.join(map(str, parts)).encode()) & 0x7FFFFFFF


def write_jsonl_gz(path, rows):
    tmp = Path(str(path) + '.tmp')
    with gzip.open(tmp, 'wt', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    os.replace(tmp, path)


def pool_path(ckpt):
    return Path(ckpt) / 'teacher_pool.jsonl.gz'


# ---- off-policy teacher-rollout pool ----------------------------------------------------------------------
def build_pool(cfg, teacher, tok, prompts, eos_ids, dev, ckpt, out):
    """One temperature-1 teacher response per training prompt (500 math, cap 192; 300 short, cap 32), each with
    a fixed rollout seed. Frozen afterwards; training cycles through it deterministically."""
    path = pool_path(ckpt)
    if path.exists():
        return
    reset_peak(dev); sync(dev); t0 = time.perf_counter()
    rows = []
    for cat, cap, bs in (('math', cfg['cap_math'], cfg['pool_batch_math']),
                         ('short', cfg['cap_short'], cfg['pool_batch_short'])):
        items = prompts[cat]
        enc = [D.encode_prompt(tok, it['text']) for it in items]
        seeds = [seed_of('pool', it['id']) for it in items]
        for i in range(0, len(items), bs):
            res = sample_batch(teacher, enc[i:i + bs], cap, eos_ids, seeds[i:i + bs], tok.pad_token_id,
                               temperature=cfg['temperature'])
            for it, s, r in zip(items[i:i + bs], seeds[i:i + bs], res):
                rows.append(dict(id=it['id'], category=cat, rollout_seed=s, tokens=r['tokens'], reason=r['reason'],
                                 n=r['n']))
        print(f'pool {cat}: {len(items)} responses', flush=True)
    sync(dev); secs = time.perf_counter() - t0
    Path(ckpt).mkdir(parents=True, exist_ok=True)
    meta = dict(seconds=secs, n_responses=len(rows), peak_mib=peak_mib(dev),
                tokens={c: sum(r['n'] for r in rows if r['category'] == c) for c in ('math', 'short')},
                eos_frac={c: sum(r['reason'] == 'eos' for r in rows if r['category'] == c)
                          / max(1, sum(r['category'] == c for r in rows)) for c in ('math', 'short')})
    (out / 'distill').mkdir(parents=True, exist_ok=True)
    jdump(meta, out / 'distill' / 'teacher_pool_meta.json')
    write_jsonl_gz(path, rows)
    print('teacher pool written', meta, flush=True)


def wait_for(path, poll=30, timeout=6 * 3600):
    t = time.time()
    while not Path(path).exists():
        if time.time() - t > timeout:
            raise TimeoutError(path)
        time.sleep(poll)


# ---- one distillation run -----------------------------------------------------------------------------------
def train_run(cfg, method, seed, teacher, tok, prompts, eos_ids, dev, ckpt, out, revs):
    name = run_name(method, seed)
    adir = Path(ckpt) / 'adapters'; adir.mkdir(parents=True, exist_ok=True)
    apath = adir / f'{name}.pt'
    ddir = out / 'distill'; ddir.mkdir(parents=True, exist_ok=True)
    if apath.exists() and (ddir / f'{name}_log.json').exists():
        print('skip existing run', name, flush=True)
        return
    seed_everything(seed)
    student = load_model(cfg, 'draft', dev, revs.get('model_draft'))
    params = attach_lora(student, cfg, seed)
    pcount = param_counts(student, cfg)
    assert student.get_output_embeddings().weight.shape[0] == teacher.get_output_embeddings().weight.shape[0]
    opt = torch.optim.AdamW(params, lr=cfg['lr'], betas=tuple(cfg['betas']), eps=cfg['adam_eps'],
                            weight_decay=cfg['weight_decay'])
    use_scaler = dev.type == 'cuda' and cfg['dtype'] == 'float16'
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    sched = D.Schedule(prompts, seed)
    pool = {r['id']: r for r in read_jsonl(pool_path(ckpt))} if method == 'off' else None
    quota = dict(math=cfg['quota_math'], short=cfg['quota_short'])
    cap = dict(math=cfg['cap_math'], short=cfg['cap_short'])
    U = cfg['update_tokens']
    enc_cache = {}
    enc = lambda it: enc_cache.setdefault(it['id'], D.encode_prompt(tok, it['text']))
    consumed = dict(math=0, short=0)
    st = dict(accum=0, loss=0.0, upd=0)
    T = dict(rollout=0.0, teacher=0.0, student=0.0, optim=0.0)
    log, pres, discarded = [], [], 0
    reset_peak(dev); sync(dev); t_start = time.perf_counter()

    def tick():
        sync(dev); return time.perf_counter()

    def update():
        t = tick()
        n = st['accum']
        if use_scaler:
            scaler.unscale_(opt)
        if n != U:
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(U / n)
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg['clip']))
        s0 = scaler.get_scale() if use_scaler else 1.0
        if use_scaler:
            scaler.step(opt); scaler.update()
            skipped = scaler.get_scale() < s0
        else:
            skipped = not (gn == gn and gn != float('inf'))
            if not skipped:
                opt.step()
        opt.zero_grad(set_to_none=True)
        st['upd'] += 1
        log.append(dict(update=st['upd'], tokens=n, loss=st['loss'] / n, grad_norm=gn, skipped=bool(skipped),
                        scale=s0, lr=cfg['lr'], math_tokens=consumed['math'], short_tokens=consumed['short'],
                        elapsed_s=time.perf_counter() - t_start))
        st['accum'], st['loss'] = 0, 0.0
        T['optim'] += tick() - t
        if st['upd'] % 20 == 0:
            print(f"{name} upd {st['upd']} loss {log[-1]['loss']:.4f} gn {gn:.3f} math {consumed['math']} "
                  f"short {consumed['short']} {log[-1]['elapsed_s']:.0f}s", flush=True)

    while True:
        cat = D.choose_category(consumed, quota)
        if cat is None:
            break
        # every response of this batch starts before the next update -> all come from the current checkpoint
        k = 1
        while k < cfg['onpolicy_max_batch'] and st['accum'] + k * cap[cat] < U:
            k += 1
        items = [sched.next(cat) for _ in range(k)]
        if method == 'off':
            resp = [dict(tokens=pool[it['id']]['tokens'], reason=pool[it['id']]['reason'],
                         rollout_seed=pool[it['id']]['rollout_seed'], source='teacher_pool') for it, _ in items]
        else:
            seeds = [seed_of('on', seed, len(pres) + discarded + j) for j in range(k)]
            t = tick()
            res = sample_batch(student, [enc(it) for it, _ in items], cap[cat], eos_ids, seeds, tok.pad_token_id,
                               temperature=cfg['temperature'], amp=True)
            T['rollout'] += tick() - t
            resp = [dict(tokens=r['tokens'], reason=r['reason'], rollout_seed=s, source='student')
                    for r, s in zip(res, seeds)]
        ckpt_upd = st['upd']
        for (it, cycle), r in zip(items, resp):
            if consumed[cat] >= quota[cat]:
                discarded += 1
                continue
            ids = enc(it)
            n_allow = min(len(r['tokens']), quota[cat] - consumed[cat])
            ri = r['tokens'][:n_allow]
            t = tick()
            with torch.no_grad():
                x = torch.as_tensor([ids + ri[:-1]], device=dev)
                tl = teacher(input_ids=x, use_cache=False, logits_to_keep=n_allow).logits[0].float()
                tlogp = torch.log_softmax(tl, -1); del tl
                tp = tlogp.exp()
            T['teacher'] += tick() - t
            first_upd = st['upd'] + 1
            a = 0
            while a < n_allow:
                b = min(n_allow, a + (U - st['accum']))
                t = tick()
                x = torch.as_tensor([ids + ri[:b - 1]], device=dev)
                with amp_ctx(dev, True):
                    sl = student(input_ids=x, use_cache=False, logits_to_keep=b - a).logits[0]
                slogp = torch.log_softmax(sl.float(), -1)
                kl = (tp[a:b] * (tlogp[a:b] - slogp)).sum()
                (scaler.scale(kl / U) if use_scaler else kl / U).backward()
                st['loss'] += float(kl.detach()); st['accum'] += b - a
                T['student'] += tick() - t
                if st['accum'] == U:
                    update()
                a = b
            consumed[cat] += n_allow
            pres.append(dict(index=len(pres), id=it['id'], category=cat, cycle=cycle, source=r['source'],
                             rollout_seed=r['rollout_seed'], rollout_checkpoint_update=ckpt_upd if method == 'on' else None,
                             tokens=r['tokens'], reason=r['reason'], n_response=len(r['tokens']), n_scored=n_allow,
                             quota_truncated=n_allow < len(r['tokens']), first_update=first_upd, last_update=st['upd'] + (1 if st['accum'] else 0)))
            del tlogp, tp
    if st['accum']:
        update()                                                     # short final update
    sync(dev); total = time.perf_counter() - t_start
    state = lora_state(student)
    save_adapter(state, apath, dict(method=method, seed=seed, cfg={k: cfg[k] for k in (
        'lora_r', 'lora_alpha', 'lora_targets')}))
    summary = dict(run=name, method=method, seed=seed, updates=st['upd'], skipped_updates=sum(l['skipped'] for l in log),
                   presentations=len(pres), discarded_rollouts=discarded,
                   scored_tokens=dict(consumed), quota_truncated=sum(p['quota_truncated'] for p in pres),
                   eos_frac=sum(p['reason'] == 'eos' for p in pres) / max(1, len(pres)),
                   mean_response_len={c: (sum(p['n_response'] for p in pres if p['category'] == c)
                                          / max(1, sum(p['category'] == c for p in pres))) for c in ('math', 'short')},
                   seconds=dict(T, total=total, other=total - sum(T.values())), peak_mib=peak_mib(dev),
                   final_loss=log[-1]['loss'] if log else None, params=pcount)
    jdump(dict(summary=summary, log=log), ddir / f'{name}_log.json')
    write_jsonl_gz(ddir / f'{name}_presentations.jsonl.gz', pres)
    print('finished', name, {k: summary[k] for k in ('updates', 'skipped_updates', 'presentations', 'scored_tokens')},
          summary['seconds'], flush=True)
    student = opt = None
    free_mem(dev)


def run_jobs(cfg, jobs, data_repo, out, ckpt, dev):
    revs = D.revisions(data_repo)
    smoke = cfg['mode'] == 'smoke'
    prompts = D.load_train_prompts(data_repo, smoke)
    tok, _ = load_tokenizers(cfg, revs)
    teacher = load_model(cfg, 'target', dev, revs.get('model_target'))
    eos_ids = eos_ids_of(teacher, tok)
    for job in jobs:
        print('=== job', job, flush=True)
        if job == 'pool':
            build_pool(cfg, teacher, tok, prompts, eos_ids, dev, ckpt, out)
            continue
        method, seed = job.split(':')
        if method == 'off':
            wait_for(pool_path(ckpt))
        train_run(cfg, method, int(seed), teacher, tok, prompts, eos_ids, dev, ckpt, out, revs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-repo', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--ckpt', required=True); ap.add_argument('--mode', default='full')
    ap.add_argument('--jobs', required=True); ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    cfg = default_config(a.mode)
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    if dev.type == 'cpu':
        torch.set_num_threads(2)
    run_jobs(cfg, a.jobs.split(','), Path(a.data_repo), Path(a.out), Path(a.ckpt), dev)


if __name__ == '__main__':
    main()
