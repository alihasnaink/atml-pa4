"""Task 1 configuration. Every number that defines a condition or a measurement lives here and is
saved to results/task1/environment.json."""

SEED = 6304
MODEL_ID = 'Qwen/Qwen2.5-1.5B'
DATA_REPO_URL = 'https://github.com/AbDu11aHHH/atml-pa4-datasets.git'
DATA_REPO_COMMIT = '6a0a9ec9da7ef3d313ee3036cfec493886723644'


def default_config(mode='full'):
    """mode: 'full' (report), 'quick' (GPU dry run on subsets), 'smoke' (tiny random model on CPU)."""
    cfg = dict(
        seed=SEED, model_id=MODEL_ID, dtype='float16', attn_implementation='sdpa', mode=mode,
        sparsities=[0.25, 0.50, 0.75], p3_sparsities=[0.50, 0.75], p3_bounds=[0.10, 0.85],
        bits=[8, 4, 3], q3_budgets=[4, 3], q3_bit_choices=[2, 3, 4, 8], group_size=128,
        s_grid=[round(0.10 + 0.05 * i, 2) for i in range(16)],      # 0.10 ... 0.85 (probe grid)
        awq_grid=[i / 20 for i in range(20)],                       # alpha in {0, 0.05, ..., 0.95}
        owl_M=5.0, owl_lambdas=[0.04, 0.08],
        calib_bs=8, eval_bs=4, hs_seq_bs=16,
        hs_full=2000, hs_diag=512,
        latency_warmup=3, latency_reps=10, prefill_lens=[512, 2048], decode_prompt_len=512, decode_tokens=64,
        fold_check_seqs=2,
        n_boot=10000, eval_unselected_candidates=True,
        qualitative_hs_orders=[0, 1, 2, 3, 4, 5], n_continuations=3, continuation_prompt_tokens=32,
        continuation_new_tokens=40,
        quick_limits=None,
    )
    if mode == 'quick':
        cfg.update(hs_full=128, hs_diag=64, latency_reps=5, n_boot=1000,
                   quick_limits=dict(calib=16, dev=8, windows=30))
    if mode == 'smoke':
        cfg.update(dtype='float32', hs_full=8, hs_diag=4, latency_warmup=1, latency_reps=5, n_boot=200,
                   calib_bs=4, eval_bs=2, hs_seq_bs=8, prefill_lens=[64, 128], decode_prompt_len=64,
                   decode_tokens=8, qualitative_hs_orders=[0, 1], continuation_new_tokens=8)
    return cfg
