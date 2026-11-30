"""Helpers shared by all PA4 tasks: JSON/JSONL I/O, seeding, device bookkeeping, environment record,
shell calls and result archiving."""
from __future__ import annotations

import gc, gzip, json, platform, random, subprocess, sys, zipfile
from pathlib import Path

import numpy as np
import torch


def _json_default(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, torch.Tensor): return o.detach().cpu().tolist()
    if isinstance(o, Path): return str(o)
    raise TypeError(type(o))


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=_json_default))


def jload(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def sh(cmd, cwd=None):
    print('$', ' '.join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


# ---- device bookkeeping (no-ops on CPU so the same code runs in the CPU smoke test) ----------------
def sync(dev):
    if dev.type == 'cuda': torch.cuda.synchronize(dev)


def reset_peak(dev):
    if dev.type == 'cuda': torch.cuda.reset_peak_memory_stats(dev)


def peak_mib(dev):
    return torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == 'cuda' else float('nan')


def alloc_mib(dev):
    return torch.cuda.memory_allocated(dev) / 2**20 if dev.type == 'cuda' else float('nan')


def free_mem(dev):
    gc.collect()
    if dev.type == 'cuda': torch.cuda.empty_cache()


def sdpa_backends(dev, n_heads, head_dim, dtype):
    """Which SDPA backends accept a causal FP16 call of this head shape on this GPU."""
    if dev.type != 'cuda':
        return {'device': 'cpu'}
    from torch.nn.attention import sdpa_kernel, SDPBackend
    q = torch.randn(1, n_heads, 512, head_dim, device=dev, dtype=dtype)
    res = {}
    for name in ['FLASH_ATTENTION', 'EFFICIENT_ATTENTION', 'CUDNN_ATTENTION', 'MATH']:
        be = getattr(SDPBackend, name, None)
        if be is None:
            res[name] = 'not in this torch'; continue
        try:
            with sdpa_kernel(be):
                torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
            res[name] = 'usable'
        except Exception as e:
            res[name] = f'unusable ({type(e).__name__})'
    return res


def env_record(dev, **extra):
    import transformers, huggingface_hub
    try:
        import datasets; dsv = datasets.__version__
    except Exception:
        dsv = None
    rec = dict(python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               transformers=transformers.__version__, huggingface_hub=huggingface_hub.__version__,
               datasets=dsv, numpy=np.__version__, device=str(dev), **extra)
    if dev.type == 'cuda':
        rec.update(gpu=torch.cuda.get_device_name(dev), capability=torch.cuda.get_device_capability(dev),
                   n_gpus=torch.cuda.device_count())
        try:
            rec['nvidia_smi'] = subprocess.run(
                ['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                capture_output=True, text=True).stdout
        except Exception:
            pass
    return rec


def pip_freeze(path):
    try:
        Path(path).write_text(subprocess.run([sys.executable, '-m', 'pip', 'freeze'],
                                             capture_output=True, text=True).stdout)
    except Exception:
        pass


def zip_results(src_dir, zip_path, arc_root=None):
    """Zip a results folder (deflate). Paths inside the archive start at `arc_root` (default: folder name)."""
    src_dir, zip_path = Path(src_dir), Path(zip_path)
    arc_root = arc_root or src_dir.name
    n = 0
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(src_dir.rglob('*')):
            if p.is_file():
                z.write(p, Path(arc_root) / p.relative_to(src_dir)); n += 1
    print(f'wrote {zip_path} ({n} files, {zip_path.stat().st_size / 1e6:.1f} MB)')
    return zip_path
