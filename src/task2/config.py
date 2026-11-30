"""Task 2 configuration. Every number that defines a condition or a measurement lives here and is saved to
results/task2/environment.json."""

SEED = 6304
SEEDS = [6304, 6305, 6306]
MODEL_ID = 'Qwen/Qwen2.5-1.5B-Instruct'
DATA_REPO_URL = 'https://github.com/AbDu11aHHH/atml-pa4-datasets.git'
DATA_REPO_COMMIT = '6a0a9ec9da7ef3d313ee3036cfec493886723644'

# Part B: every trained (architecture, K, training regime). B3 intervention = 'delta' (see notes).
B_RUNS = (
    [('dense', k, 'mixed') for k in (4, 8, 16)] + [('dense', 16, 'near')]
    + [('window', k, 'near') for k in (4, 8, 16)] + [('window', 16, 'mixed')]
    + [('linear', k, 'mixed') for k in (4, 8, 16)]
    + [('localdil', k, 'mixed') for k in (4, 16)]
    + [('delta', 16, 'mixed')]
)

B3_PREDICTION = (
    'Prediction (written before any B3 training or evaluation): the delta-rule state update '
    '(S <- S + beta*(v - S^T k) k^T, keys L2-normalised, beta = sigmoid(W x)) overwrites the value stored '
    'for a key instead of adding to it, so associations interfere less inside the same fixed d x d state. '
    'At K=16 in the mixed regime it should reach higher near, far and mixed accuracy than ELU+1 linear '
    'attention with the same state size, and stay below dense softmax attention. Distance should matter '
    'less than for the W=64 window, because the state carries information across any distance.')


def run_name(arch, k, regime):
    return f'{arch}_K{k}_{regime}'


def default_config(mode='full'):
    """mode: 'full' (report), 'quick' (short GPU dry run; never report it), 'smoke' (CPU, tiny)."""
    cfg = dict(
        seed=SEED, seeds=SEEDS, mode=mode,
        # ---- Part A: attention operators ----------------------------------------------------------------
        a_B=2, a_H=4, a_d=64, a_lengths=[256, 512, 1024, 2048, 4096, 8192], a_dtypes=['float32', 'float16'],
        a_tile=128, a_tile_sizes=[32, 64, 128, 256], a_tile_check_lengths=[256, 1024],
        a_warmup=3, a_reps=10, a_mem_safety=0.85, a_extreme_scale=30.0,
        # ---- Part B: MQAR ---------------------------------------------------------------------------------
        b_T=256, b_vocab=256, b_d=128, b_heads=4, b_layers=2, b_mlp_mult=4, b_n_values=64,
        b_lr=8e-4, b_wd=0.01, b_bs=32, b_updates=4500, b_warmup=200, b_final_lr_frac=0.15, b_clip=1.0,
        b_eval_at=[500, 1000, 1500, 2000, 3000, 4500], b_log_every=50,
        b_window=64, b_dil_step=4, b_dil_n=64, b_delta_chunk=32, b_eps=1e-6,
        b_test_per_cell=1024, b_dev_per_cell=256, b_eval_bs=256,
        b_topk=[8, 32], b_dist_bins=[0, 32, 64, 128, 256],
        b_sweep_T=[256, 1024, 4096, 8192], b_sweep_B=2, b_sweep_warmup=3, b_sweep_reps=10,
        b_gen_workers=3,
        # ---- Part C: KV cache ------------------------------------------------------------------------------
        model_id=MODEL_ID, dtype='float16', attn_implementation='sdpa',
        c_sinks=8, c_recent=64, c_group=64, c_bits=4, c_hybrid_bits=2, c_index_bytes=2,
        c_pool_kernel=7, c_max_new=12, c_n_boot=10000,
        c_validate_ids=['KV-2048-start-0-00', 'KV-2048-middle-8-00', 'KV-2048-end-2-00',
                        'KV-4096-start-8-00', 'KV-4096-middle-0-00', 'KV-4096-end-2-00'],
        c_qual_ids=['KV-2048-middle-8-01', 'KV-4096-start-2-01', 'KV-4096-middle-8-01', 'KV-4096-end-0-01'],
        c_bench_batches=[1, 8], c_bench_lengths=[2048, 4096], c_bench_warmup=3, c_bench_reps=10,
        c_case_limit=None,
    )
    if mode == 'quick':
        cfg.update(a_lengths=[256, 1024, 4096], a_reps=3, b_updates=300, b_eval_at=[100, 300],
                   b_test_per_cell=128, b_dev_per_cell=64, b_sweep_T=[256, 1024], b_sweep_reps=3,
                   c_case_limit=18, c_n_boot=1000, c_bench_reps=3)
    if mode == 'smoke':
        cfg.update(a_B=1, a_H=2, a_d=16, a_lengths=[32, 96], a_tile=16, a_tile_sizes=[8, 16, 32],
                   a_tile_check_lengths=[32, 96], a_warmup=1, a_reps=2,
                   b_d=32, b_heads=4, b_bs=8, b_updates=24, b_warmup=4, b_eval_at=[12, 24], b_log_every=4,
                   b_test_per_cell=8, b_dev_per_cell=4, b_eval_bs=32, b_sweep_T=[256, 512], b_sweep_reps=2,
                   b_sweep_warmup=1, b_gen_workers=1, b_delta_chunk=16,
                   dtype='float32', c_case_limit=3, c_max_new=4, c_n_boot=200, c_bench_batches=[1, 2],
                   c_bench_lengths=[256], c_bench_reps=2, c_bench_warmup=1,
                   c_validate_ids=['KV-2048-start-0-00'], c_qual_ids=['KV-2048-start-0-00'])
    return cfg
