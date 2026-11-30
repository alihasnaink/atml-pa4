"""CPU smoke test of the whole Task 2 pipeline with tiny settings: Part A on small tensors, Part B with a few
updates, Part C with a tiny random Qwen2 (real Instruct tokenizer from the local HF cache) on 3 prompts.
It checks that the code runs end to end; the numbers mean nothing.
Usage: python scripts/smoke_task2.py DATA_REPO [output_dir] [parts]   (parts: any of a,b,c; default abc)"""
import os, sys, time
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
torch.set_num_threads(2)
from src.common import seed_everything, zip_results, jdump
from src.task2.config import default_config
from src.task2 import part_a, part_c, analysis
from src.task2.mqar_train import run_part_b
from src.task2.data import load_kv_cases

t0 = time.time()
data_repo = Path(sys.argv[1])
work = Path(sys.argv[2] if len(sys.argv) > 2 else 'smoke2_work')
parts = sys.argv[3] if len(sys.argv) > 3 else 'abc'
cfg = default_config('smoke'); seed_everything(cfg['seed'])
out = work / 'results' / 'task2_smoke'; out.mkdir(parents=True, exist_ok=True)
dev = torch.device('cpu')
jdump(cfg, out / 'config.json')
if 'a' in parts:
    part_a.run_part_a(cfg, dev, out)
if 'b' in parts:
    failed_b = run_part_b(cfg, data_repo, out, dev, work / 'ckpt')
    assert not failed_b, failed_b
if 'c' in parts:
    cases = load_kv_cases(data_repo, cfg['c_case_limit'])
    failed_c = part_c.run_part_c(cfg, dev, out, cases)
    assert not failed_c, failed_c
man = analysis.run_all(out, cfg, time.time() - t0)
zip_results(work / 'results', work / 'results.zip', arc_root='results')
errs = [p.name for p in out.rglob('*error*.json')]
print('error files:', errs)
for k in ('part_a', 'part_b', 'part_c'):
    assert 'analysis_error' not in man.get(k, {}), man[k]
assert not errs, errs
print('SMOKE2 OK')
