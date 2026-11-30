"""Course data for Task 3: GSM8K train/test selections (materialised exactly as setup_data.py --public does
for these two files), short-form train/test JSONL, the supplied prefix banks, the common chat format, the
seeded round-robin training schedule and answer scoring."""
from __future__ import annotations

import glob, importlib, random, re, shutil, sys
from pathlib import Path

from ..common import jload, read_jsonl, sh
from .config import DATA_REPO_URL, DATA_REPO_COMMIT

GSM_FILES = {'train': 'gsm8k_train', 'test': 'gsm8k_test'}


def prepare_course_data(data_repo, kaggle_input='/kaggle/input', smoke=False):
    """Clone the course repository at the pinned commit (or reuse an attached copy), resolve the Hugging Face
    revision lock, and materialise the two GSM8K selections (no C4/WikiText download: Task 3 does not use them)."""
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
    if not smoke:
        materialize_gsm8k(data_repo)
    return data_repo


def _setup_module(data_repo):
    sd = str(Path(data_repo) / 'scripts')
    if sd not in sys.path:
        sys.path.insert(0, sd)
    return importlib.import_module('setup_data')


def materialize_gsm8k(data_repo):
    """Same records, file names and format as setup_data.public_assets() for the GSM8K train/test selections,
    at the locked dataset revision (resolved and saved on first use)."""
    sd = _setup_module(data_repo)
    rev = sd.revisions()
    from datasets import load_dataset
    sd.PUBLIC.mkdir(parents=True, exist_ok=True)
    for split, name in GSM_FILES.items():
        fn = sd.PUBLIC / f'{name}_locked.jsonl.gz'
        if fn.exists():
            continue
        selected = sd.read(sd.MAN / f'{name}_ids.jsonl')
        ds = load_dataset(sd.REPOS['gsm8k'][1], 'main', split=split, revision=rev['gsm8k'])
        if max(x['row_index'] for x in selected) >= len(ds):
            raise RuntimeError(f'Invalid {name} indices')
        import json
        sd.save_lines(fn, (dict(order=x['order'], source_row_index=x['row_index'], example=dict(ds[x['row_index']]),
                                source_sha256=sd.hash_text(json.dumps(dict(ds[x['row_index']]), sort_keys=True,
                                                                      default=str))) for x in selected))
    return rev


def revisions(data_repo):
    p = Path(data_repo) / 'data' / 'local_source_revisions.json'
    return jload(p)['revisions'] if p.exists() else {}


def bank_path(data_repo):
    return Path(data_repo) / 'data' / 'prefix_banks' / 'prefix_banks_locked.jsonl.gz'


def prefix_bank_command(data_repo, limit=None):
    """Command that builds the supplied teacher/original-draft banks (CUDA required)."""
    cmd = [sys.executable, '-u', 'scripts/setup_data.py', '--prefix-banks']
    if limit:
        cmd += ['--limit-prefix-prompts', str(limit)]
    return cmd


# ---- prompts ---------------------------------------------------------------------------------------------
def _fake_gsm(split, n):
    """Smoke mode only (no download): arithmetic word problems in the GSM8K record format."""
    rng = random.Random(f'smoke-gsm-{split}')
    out = []
    for i in range(n):
        a, b = rng.randint(2, 50), rng.randint(2, 50)
        out.append(dict(order=i, source_row_index=i, example=dict(
            question=f'Tom has {a} apples and buys {b} more. How many apples does he have now?',
            answer=f'{a} + {b} = {a + b}\n#### {a + b}')))
    return out


def gsm_records(data_repo, split, smoke=False):
    if smoke:
        return _fake_gsm(split, 500 if split == 'train' else 60)
    return read_jsonl(Path(data_repo) / 'data' / 'public_locked' / f'{GSM_FILES[split]}_locked.jsonl.gz')


def gsm_gold(answer):
    return answer.split('####')[-1].strip().replace(',', '')


def load_train_prompts(data_repo, smoke=False):
    """{'math': [...500], 'short': [...300]} with id, text, category, family."""
    math = [dict(id=f'GSM8K-train-{r["order"]:04d}', text=r['example']['question'], category='math',
                 gold=gsm_gold(r['example']['answer']), source_row=r['source_row_index'])
            for r in gsm_records(data_repo, 'train', smoke)]
    short = [dict(id=x['id'], text=x['input'], category='short', gold=x['answer'], family=x['family'])
             for x in read_jsonl(Path(data_repo) / 'data' / 'short_form' / 'short_train.jsonl')]
    assert len(math) == 500 and len(short) == 300, (len(math), len(short))
    return dict(math=math, short=short)


def load_test_prompts(data_repo, smoke=False, limit=None):
    """120 held-out prompts: 60 GSM8K test (ids GSM8K-0000.. as in the prefix banks) and 60 short-form
    (30 familiar, 30 shifted templates). `limit` keeps an equal number per domain (quick/smoke only)."""
    math = [dict(id=f'GSM8K-{r["order"]:04d}', text=r['example']['question'], domain='math',
                 gold=gsm_gold(r['example']['answer']), source_row=r['source_row_index'])
            for r in gsm_records(data_repo, 'test', smoke)]
    short = [dict(id=x['id'], text=x['input'], domain=x['split'], gold=x['answer'], family=x['family'])
             for x in read_jsonl(Path(data_repo) / 'data' / 'short_form' / 'short_test.jsonl')]
    assert len(math) == 60 and len(short) == 60
    for j, x in enumerate(math + short):      # j = index in the full 120-prompt list (prefix-bank seed formula)
        x['order'] = j
    if limit:
        k = max(1, limit // 3)
        fam = [x for x in short if x['domain'] == 'familiar'][:k]
        shi = [x for x in short if x['domain'] == 'shifted'][:k]
        math, short = math[:limit - 2 * k], fam + shi
    return math + short


def encode_prompt(tok, text):
    """Common non-thinking assistant format (identical to the prefix-bank script): one user turn, Qwen's
    default system prompt from the chat template, generation prompt appended."""
    return list(tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=True,
                                        add_generation_prompt=True))


def tokenizer_agreement(tok_t, tok_d, texts):
    strings = ['Example 123', 'Hello there', 'A complicated example with 𝜋', '#### 42', '2023-04-19']
    bad_s = [s for s in strings if tok_t.encode(s) != tok_d.encode(s)]
    bad_p = [i for i, t in enumerate(texts) if encode_prompt(tok_t, t) != encode_prompt(tok_d, t)]
    return dict(n_strings=len(strings), string_mismatch=bad_s, n_prompts=len(texts), prompt_mismatch=bad_p,
                eos_target=tok_t.eos_token_id, eos_draft=tok_d.eos_token_id,
                vocab_target=len(tok_t), vocab_draft=len(tok_d), ok=not bad_s and not bad_p)


# ---- training schedule ----------------------------------------------------------------------------------
class Schedule:
    """Fixed, seeded round-robin permutation within each quota category; prompts are reused after a category
    is exhausted. The same object (same seed) defines the prompt order for both methods."""

    def __init__(self, prompts, seed):
        self.prompts = prompts
        self.perm = {}
        for cat in ('math', 'short'):
            rng = random.Random(f'PA4-T3-schedule:{seed}:{cat}')
            p = list(range(len(prompts[cat]))); rng.shuffle(p)
            self.perm[cat] = p
        self.ptr = {'math': 0, 'short': 0}

    def next(self, cat):
        i = self.ptr[cat]; self.ptr[cat] += 1
        n = len(self.perm[cat])
        return self.prompts[cat][self.perm[cat][i % n]], i // n


def choose_category(consumed, quota):
    """Interleave categories by the fraction of each token quota already scored (ties -> math)."""
    open_ = [c for c in ('math', 'short') if consumed[c] < quota[c]]
    if not open_:
        return None
    return min(open_, key=lambda c: (consumed[c] / quota[c], c != 'math'))


# ---- answer scoring --------------------------------------------------------------------------------------
_NUM = re.compile(r'-?\d[\d,]*(?:\.\d+)?')
_MONTHS = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october',
           'november', 'december']


def _to_float(s):
    try:
        return float(s.replace(',', '').rstrip('.'))
    except Exception:
        return None


def extract_math_answer(text):
    """Last \\boxed{...} if present, otherwise the last number in the response."""
    boxed = re.findall(r'\\boxed\{([^{}]*)\}', text)
    if boxed:
        nums = _NUM.findall(boxed[-1])
        if nums:
            return nums[-1].replace(',', ''), 'boxed'
    nums = _NUM.findall(text)
    return (nums[-1].replace(',', ''), 'last_number') if nums else (None, 'none')


def score_math(text, gold):
    pred, how = extract_math_answer(text)
    g, p = _to_float(gold), (_to_float(pred) if pred is not None else None)
    return dict(pred=pred, extraction=how, extractable=pred is not None,
                correct=bool(p is not None and g is not None and abs(p - g) < 1e-6))


def score_short(text, gold, family):
    """Correct: normalised response equals the answer. Compliant: the response is only the requested field in
    the requested form (full month name / digits / two-letter code), allowing surrounding spaces and a final
    period."""
    s = text.strip().strip('"\'`*').rstrip('.').strip()
    correct = s.lower() == str(gold).strip().lower()
    pat = {0: r'(?i)(%s)' % '|'.join(_MONTHS), 1: r'\d+', 2: r'[A-Z]{2}'}[int(family)]
    compliant = re.fullmatch(pat, s) is not None
    contains = re.search(r'(?<![A-Za-z0-9])%s(?![A-Za-z0-9])' % re.escape(str(gold)), text, re.I) is not None
    return dict(pred=s[:80], correct=bool(correct), compliant=bool(compliant), contains_answer=bool(contains))


def score_response(text, prompt):
    if prompt['domain'] == 'math':
        return score_math(text, prompt['gold'])
    return score_short(text, prompt['gold'], prompt['family'])
