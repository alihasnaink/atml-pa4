"""CPU smoke test of the whole Task 1 pipeline: a tiny random Qwen2 model on synthetic data, running the
same stages as the notebook. It checks that the code runs end to end; the numbers mean nothing.
Usage: python scripts/smoke_task1.py [output_dir]"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.common import seed_everything, zip_results
from src.task1.config import default_config
from src.task1 import data as t1data, pipeline as P, analysis as A
from src.task1.workspace import Workspace

t_start = time.time()
work = Path(sys.argv[1] if len(sys.argv) > 1 else 'smoke_work')
cfg = default_config('smoke')
seed_everything(cfg['seed'])
ws = Workspace(cfg, work / 'results' / 'task1_smoke', torch.device('cpu'))
ws.load_model()
ws.attach_data(t1data.synthetic(cfg['seed']))
P.stage_baseline(ws)
P.stage_probes(ws)
P.stage_p1_p2(ws)
P.stage_p3(ws)
P.stage_q1_q2(ws)
P.stage_q3(ws)
P.stage_nm24(ws)
P.stage_posthoc(ws)
m = A.run_all(ws, time.time() - t_start)
zip_results(work / 'results', work / 'results.zip', arc_root='results')
print('failed conditions:', m['failed'])
assert not m['failed'], m['failed']
print('SMOKE OK')
