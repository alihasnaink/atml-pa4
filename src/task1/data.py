"""Course data for Task 1: preparation via the course repository, loading of the locked selections,
lm-evaluation-harness HellaSwag formatting, and synthetic data for the CPU smoke test."""
from __future__ import annotations

import glob, random, re, shutil, sys
from pathlib import Path

from ..common import jload, read_jsonl, sh
from .config import DATA_REPO_URL, DATA_REPO_COMMIT


def prepare_course_data(data_repo, kaggle_input='/kaggle/input'):
    """Clone the course data repository at the pinned commit (or reuse one prepared by an earlier run that
    is attached as an input, so all tasks share one revision lock) and run `setup_data.py --public`."""
    data_repo = Path(data_repo)
    if not data_repo.exists():
        prepared = sorted(glob.glob(f'{kaggle_input}/**/atml-pa4-datasets/data/local_source_revisions.json',
                                    recursive=True))
        if prepared:
            src = Path(prepared[0]).parents[1]
            print('Reusing prepared course data from', src)
            shutil.copytree(src, data_repo)
            sh(['chmod', '-R', 'u+w', data_repo])
        else:
            sh(['git', 'clone', '-q', DATA_REPO_URL, data_repo])
            sh(['git', '-C', data_repo, 'checkout', '-q', DATA_REPO_COMMIT])
    sh([sys.executable, 'scripts/setup_data.py', '--public'], cwd=data_repo)   # skips existing files
    sh([sys.executable, 'scripts/check_setup.py'], cwd=data_repo)
    return data_repo


def load_public(data_repo, quick_limits=None):
    data_repo = Path(data_repo)
    pub = data_repo / 'data' / 'public_locked'
    rows = dict(
        revisions=jload(data_repo / 'data' / 'local_source_revisions.json')['revisions'],
        data_repo_commit=DATA_REPO_COMMIT,
        calib=read_jsonl(pub / 'c4_calibration_locked.jsonl.gz'),
        dev=read_jsonl(pub / 'c4_development_locked.jsonl.gz'),
        wiki=read_jsonl(pub / 'wikitext2_test_windows_locked.jsonl.gz'),
        c4val=read_jsonl(pub / 'c4_validation_windows_locked.jsonl.gz'),
        hellaswag=sorted(read_jsonl(pub / 'hellaswag_val_locked.jsonl.gz'), key=lambda r: r['order']),
    )
    assert len(rows['calib']) == 128 and all(len(r['token_ids']) == 512 for r in rows['calib'])
    assert len(rows['dev']) == 32 and all(len(r['token_ids']) == 512 for r in rows['dev'])
    assert not ({r['source_row'] for r in rows['calib']} & {r['source_row'] for r in rows['dev']})
    for k in ('wiki', 'c4val'):
        assert sum(r['scored_tokens'] for r in rows[k]) == 50000
        assert all(r['score_target_offsets'] == [1, len(r['token_ids'])] for r in rows[k])
    assert [r['order'] for r in rows['hellaswag']] == list(range(2000))
    if quick_limits:
        rows['calib'] = rows['calib'][:quick_limits['calib']]
        rows['dev'] = rows['dev'][:quick_limits['dev']]
        rows['wiki'] = rows['wiki'][:quick_limits['windows']]
        rows['c4val'] = rows['c4val'][:quick_limits['windows']]
    return rows


def synthetic(seed):
    """Random-token stand-ins with the same schema, for the CPU smoke test only."""
    rng = random.Random(seed)
    ids = lambda n: [rng.randrange(100, 150000) for _ in range(n)]
    def wins(n):
        out = []
        for i in range(n):
            t = ids(rng.choice([80, 300, 512]))
            out.append(dict(source_row=i, token_offset=0, token_ids=t, scored_tokens=len(t) - 1,
                            score_target_offsets=[1, len(t)]))
        return out
    hs = [dict(order=i, source_row_index=i, example=dict(
        activity_label='Cooking', ctx_a='A man is in a kitchen.', ctx_b='he',
        endings=['cuts an onion.', 'drives a car [title] fast.', 'sings loudly.', 'opens the fridge.'],
        label=str(i % 4))) for i in range(8)]
    return dict(revisions={'model_base': None}, data_repo_commit=None,
                calib=[dict(source_row=i, token_ids=ids(512)) for i in range(8)],
                dev=[dict(source_row=100 + i, token_ids=ids(512)) for i in range(4)],
                wiki=wins(6), c4val=wins(5), hellaswag=hs)


# ---- HellaSwag, lm-evaluation-harness conventions -------------------------------------------------
def hs_preprocess(text):
    text = text.strip()
    text = text.replace(' [title]', '. ')
    text = re.sub('\\[.*?\\]', '', text)
    text = text.replace('  ', ' ')
    return text


def encode_pair(tok, context, continuation):
    """lm-evaluation-harness HFLM._encode_pair: trailing context spaces move to the continuation and the
    continuation tokens are taken from the joint encoding."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tok(context + continuation, add_special_tokens=False)['input_ids']
    ctx = tok(context, add_special_tokens=False)['input_ids']
    return ctx, whole[len(ctx):]


def build_hs_items(tok, rows):
    items = []
    for r in rows:
        ex = r['example']
        ctx = ex['ctx_a'] + ' ' + ex['ctx_b'].capitalize()
        query = hs_preprocess(ex['activity_label'] + ': ' + ctx)
        choices = [hs_preprocess(e) for e in ex['endings']]
        items.append(dict(order=r['order'], query=query, choices=choices, gold=int(ex['label']),
                          enc=[encode_pair(tok, query, ' ' + c) for c in choices],
                          clen=[float(len(c)) for c in choices]))
    return items
