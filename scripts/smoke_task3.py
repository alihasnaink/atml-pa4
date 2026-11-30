"""CPU smoke test of the whole Task 3 pipeline with tiny random Qwen2 target/draft models (real Instruct tokenizer
from the local HF cache), tiny token quotas and a few prompts. It checks that the code runs end to end; the
numbers mean nothing (the toy sampler tests are real, at a reduced sample size).
Usage: python scripts/smoke_task3.py DATA_REPO [output_dir] [steps]   (steps: any of t,v,p,b,a; default tvpba)"""
import os, sys, time
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
torch.set_num_threads(2)
from src.common import seed_everything, zip_results, jdump
from src.task3.config import default_config
from src.task3 import distill, run, analysis

t0 = time.time()
data_repo = Path(sys.argv[1])
work = Path(sys.argv[2] if len(sys.argv) > 2 else 'smoke3_work')
steps = sys.argv[3] if len(sys.argv) > 3 else 'tvpba'
cfg = default_config('smoke'); seed_everything(cfg['seed'])
out = work / 'results' / 'task3_smoke'; out.mkdir(parents=True, exist_ok=True)
ckpt = work / 'ckpt'
dev = torch.device('cpu')
jdump(cfg, out / 'config.json')
if 't' in steps:
    distill.run_jobs(cfg, ['pool', 'off:6304', 'on:6304', 'off:6305', 'on:6305'], data_repo, out, ckpt, dev)
if 'v' in steps:
    run.stage_validate(cfg, data_repo, out, dev)
if 'p' in steps:
    run.stage_post_train(cfg, data_repo, out, ckpt, dev)
if 'b' in steps:
    run.stage_bench(cfg, data_repo, out, ckpt, dev)
if 'a' in steps:
    man = analysis.run_all(out, cfg, time.time() - t0)
    zip_results(work / 'results', work / 'results.zip', arc_root='results')
    assert 'analysis_errors' not in man or not man['analysis_errors'], man.get('analysis_errors')
print(f'smoke test finished in {time.time() - t0:.0f}s')
