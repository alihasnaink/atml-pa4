"""Course data for Task 2: the data repository (bundled MQAR splits, MQAR generator, KV retrieval cases),
MQAR arrays for training/evaluation, and tokenisation of the retrieval prompts."""
from __future__ import annotations

import glob, importlib.util, shutil, sys
import multiprocessing as mp
from pathlib import Path

import numpy as np

from ..common import jload, read_jsonl, sh
from .config import DATA_REPO_URL, DATA_REPO_COMMIT


def prepare_course_data(data_repo, kaggle_input='/kaggle/input', lock_revisions=True):
    """Clone the course repository at the pinned commit (or reuse an attached copy that already holds a
    revision lock), run the bundled-asset validation and the MQAR invariant checks, and resolve the
    Hugging Face revision lock (no dataset download: Task 2 uses only bundled files and the Instruct model)."""
    data_repo = Path(data_repo)
    if not data_repo.exists():
        prepared = sorted(glob.glob(f'{kaggle_input}/**/atml-pa4-datasets/data/local_source_revisions.json',
                                    recursive=True))
        if prepared:
            src = Path(prepared[0]).parents[1]
            print('Reusing course data from', src)
            shutil.copytree(src, data_repo)
            sh(['chmod', '-R', 'u+w', data_repo])
        else:
            sh(['git', 'clone', '-q', DATA_REPO_URL, data_repo])
            sh(['git', '-C', data_repo, 'checkout', '-q', DATA_REPO_COMMIT])
    sh([sys.executable, 'scripts/mqar_generator.py'], cwd=data_repo)      # 9,216 held-out invariant checks
    try:
        sh([sys.executable, 'scripts/validate_assets.py'], cwd=data_repo)
    except Exception as e:                                               # recorded, not fatal (short-form files are Task 3)
        print('validate_assets.py reported:', e)
    if lock_revisions:
        sh([sys.executable, '-c', 'import setup_data; print(setup_data.revisions())'], cwd=data_repo / 'scripts')
    return data_repo


def revisions(data_repo):
    p = Path(data_repo) / 'data' / 'local_source_revisions.json'
    return jload(p)['revisions'] if p.exists() else {}


def load_generator(data_repo):
    spec = importlib.util.spec_from_file_location('mqar_generator', Path(data_repo) / 'scripts' / 'mqar_generator.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


# ---- MQAR ---------------------------------------------------------------------------------------------
def to_arrays(rows):
    """Records with the same K -> dict of arrays. Query fields are sorted by query position (as supplied)."""
    k = rows[0]['K']; assert all(r['K'] == k for r in rows)
    return dict(
        tokens=np.array([r['tokens'] for r in rows], dtype=np.int64),
        qpos=np.array([r['query_positions'] for r in rows], dtype=np.int64),
        ans=np.array([r['answer_ids'] for r in rows], dtype=np.int64),
        src=np.array([r['source_positions'] for r in rows], dtype=np.int64),
        dist=np.array([r['distances'] for r in rows], dtype=np.int64),
        ids=np.array([r['id'] for r in rows]),
    )


def load_mqar_split(data_repo, split, per_cell=None):
    """{(K, regime): arrays} for the frozen 'test' or 'development' file; the first `per_cell` rows of each
    cell in file order when a limit is given (quick/smoke modes only)."""
    rows = read_jsonl(Path(data_repo) / 'data' / 'mqar' / f'mqar_{split}.jsonl.gz')
    cells = {}
    for r in rows:
        cells.setdefault((r['K'], r['regime']), []).append(r)
    return {c: to_arrays(v[:per_cell] if per_cell else v) for c, v in sorted(cells.items())}


_GEN = None


def _init_gen(path):
    global _GEN
    spec = importlib.util.spec_from_file_location('mqar_generator', path)
    _GEN = importlib.util.module_from_spec(spec); spec.loader.exec_module(_GEN)


def _make(args):
    k, regime, lo, hi = args
    rows = [_GEN.make_example('train', k, regime, i) for i in range(lo, hi)]   # make_example validates each row
    a = to_arrays(rows)
    return a['tokens'].astype(np.uint8), a['qpos'].astype(np.int16), a['ans'].astype(np.uint8)


def train_stream(data_repo, cache_dir, k, regime, n, workers=1):
    """Training examples 0..n-1 of the supplied deterministic 'train' stream for (K, regime), cached as .npz."""
    cache = Path(cache_dir) / f'train_K{k}_{regime}_{n}.npz'
    if cache.exists():
        z = np.load(cache); return dict(tokens=z['tokens'], qpos=z['qpos'], ans=z['ans'])
    gen_path = str(Path(data_repo) / 'scripts' / 'mqar_generator.py')
    step = 4096; jobs = [(k, regime, lo, min(n, lo + step)) for lo in range(0, n, step)]
    if workers > 1:
        with mp.get_context('spawn').Pool(workers, initializer=_init_gen, initargs=(gen_path,)) as pool:
            parts = pool.map(_make, jobs)
    else:
        _init_gen(gen_path); parts = [_make(j) for j in jobs]
    out = dict(tokens=np.concatenate([p[0] for p in parts]), qpos=np.concatenate([p[1] for p in parts]),
               ans=np.concatenate([p[2] for p in parts]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


# ---- KV retrieval cases ----------------------------------------------------------------------------------
def load_kv_cases(data_repo, limit=None):
    rows = read_jsonl(Path(data_repo) / 'data' / 'kv_retrieval' / 'kv_retrieval_cases.jsonl.gz')
    assert len(rows) == 180 and len({r['id'] for r in rows}) == 180
    for r in rows:
        assert r['user_text'][r['evidence_char_start']:r['evidence_char_end']] == r['evidence_text']
        assert 'QUESTION_BEGIN' in r['user_text'] and len(r['code']) == 5
    return rows[:limit] if limit else rows


def encode_case(tok, case):
    """Chat-templated token ids of one case, split into the pre-question context and the question suffix
    (which ends with the assistant generation prompt). Evidence/code token indices are derived from the
    character spans; they are used for evaluation only and never passed to a retention policy."""
    text = tok.apply_chat_template([{'role': 'user', 'content': case['user_text']}], tokenize=False,
                                   add_generation_prompt=True)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc['input_ids'], enc['offset_mapping']
    u0 = text.index(case['user_text'])
    qc = u0 + case['user_text'].index('QUESTION_BEGIN')
    split = next(i for i, (a, b) in enumerate(offs) if a >= qc)
    straddle = offs[split - 1][1] > qc
    es, ee = u0 + case['evidence_char_start'], u0 + case['evidence_char_end']
    cs = es + case['evidence_text'].index(case['code']); ce = cs + 5
    overlap = lambda a0, a1: [i for i, (a, b) in enumerate(offs) if b > a0 and a < a1 and b > a]
    ev, code_tok = overlap(es, ee), overlap(cs, ce)
    ans = tok(case['code'], add_special_tokens=False)['input_ids']
    return dict(id=case['id'], ids=ids, split=split, straddle=straddle, n_total=len(ids), n_context=split,
                n_suffix=len(ids) - split, evidence_tokens=ev, code_tokens=code_tok, answer_ids=ans,
                code=case['code'], length=case['target_tokens'], position=case['position'],
                distractors=case['distractors'])
