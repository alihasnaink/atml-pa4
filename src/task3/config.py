"""Task 3 configuration. Every number that defines a condition or a measurement lives here and is saved to
results/task3/environment.json."""

SEED = 6304
TRAIN_SEEDS = [6304, 6305]
METHODS = ['off', 'on']                    # off-policy (teacher-rollout pool) / on-policy (current-student rollouts)
TARGET_ID = 'Qwen/Qwen2.5-1.5B-Instruct'   # teacher and speculative target
DRAFT_ID = 'Qwen/Qwen2.5-0.5B-Instruct'    # initial draft / student
DATA_REPO_URL = 'https://github.com/AbDu11aHHH/atml-pa4-datasets.git'
DATA_REPO_COMMIT = '6a0a9ec9da7ef3d313ee3036cfec493886723644'

# Supplied banks (setup_data.py --prefix-banks) and the banks this task generates itself.
SUPPLIED_BANKS = ['teacher', 'original_draft']
SPEC_BANK = 'exact_spec_original_gamma4'   # own exact sampler, original draft, gamma = 4
PURE_TARGET_BANK = 'target_pure'           # own target-only sampler (pure temperature-1, no repetition penalty)


def run_name(method, seed):
    return f'{method}_s{seed}'


def draft_names():
    """'original' plus one merged draft per (method, seed), in a fixed order."""
    return ['original'] + [run_name(m, s) for s in TRAIN_SEEDS for m in METHODS]


def student_bank(name):
    return f'student_{name}'


def default_config(mode='full'):
    """mode: 'full' (report), 'quick' (short GPU dry run; never report it), 'smoke' (CPU, tiny models)."""
    cfg = dict(
        seed=SEED, train_seeds=TRAIN_SEEDS, methods=METHODS, mode=mode,
        target_id=TARGET_ID, draft_id=DRAFT_ID, dtype='float16', attn_implementation='sdpa',
        temperature=1.0, top_p=1.0,
        # ---- distillation (fixed by the assignment) --------------------------------------------------------
        quota_math=30000, quota_short=10000, cap_math=192, cap_short=32,
        update_tokens=256, lr=3e-4, weight_decay=0.01, clip=1.0, betas=(0.9, 0.999), adam_eps=1e-8,
        lora_r=8, lora_alpha=16, lora_dropout=0.0, lora_targets=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        pool_batch_math=16, pool_batch_short=64, onpolicy_max_batch=8,
        # ---- sampler validation -----------------------------------------------------------------------------
        toy_n=100000, toy_len=3, toy_gammas=[1, 2, 4], toy_alpha=0.01, toy_seed=SEED,
        # ---- prefix banks --------------------------------------------------------------------------------
        bank_cap=192, bank_gamma=4, bank_batch=40,
        pos_bins=[(1, 16), (17, 32), (33, 64)], long_bin=(65, 192),
        n_disagreements=3,
        # ---- speculative benchmark ---------------------------------------------------------------------------
        gammas=[2, 4], reps=2, speed_cap=64, fixed64_n_math=24, fixed64_reps=2,
        quality_cap_math=512, quality_cap_short=32, quality_reps=2, quality_batch=60,
        warmup_prompts=2, unmerged_draft='on_s6304', unmerged_gamma=4, unmerged_n_per_domain=12,
        out_len_bins=[(1, 8), (9, 32), (33, 64)],
        micro_lengths=[64, 256, 512, 1024], micro_warmup=5, micro_reps=20, micro_ref_length=256,
        n_boot=10000, test_limit=None,
    )
    if mode == 'quick':
        cfg.update(quota_math=3000, quota_short=1000, toy_n=20000, test_limit=12, reps=1, fixed64_n_math=4,
                   fixed64_reps=1, quality_reps=1, micro_reps=5, n_boot=2000, unmerged_n_per_domain=3)
    if mode == 'smoke':
        cfg.update(quota_math=240, quota_short=80, cap_math=24, cap_short=8, update_tokens=64,
                   pool_batch_math=4, pool_batch_short=8, toy_n=20000, toy_gammas=[1, 2, 4],
                   bank_cap=24, bank_batch=8, pos_bins=[(1, 4), (5, 8), (9, 16)], long_bin=(17, 24),
                   test_limit=6, reps=1, speed_cap=12, fixed64_n_math=2, fixed64_reps=1,
                   quality_cap_math=16, quality_cap_short=8, quality_reps=1, quality_batch=8,
                   warmup_prompts=1, unmerged_n_per_domain=1, out_len_bins=[(1, 4), (5, 12)],
                   micro_lengths=[16, 32], micro_warmup=1, micro_reps=2, micro_ref_length=32,
                   n_boot=500, dtype='float32')
    return cfg
