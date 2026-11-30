# ATML PA4

EE-5102/CS-6304 Programming Assignment 4. The code is in the `pa4/` package; each task has a notebook in
`notebooks/` that only orchestrates (it is built from the percent-format `.py` next to it with
`python tools/py2nb.py notebooks/<name>.py`).

## Task 1: pruning and quantization

- Notebook: `notebooks/task1_compression.ipynb`. Run it on Kaggle (GPU T4 x2, Internet on, Save & Run All).
  It clones this repository, prepares the course data
  ([atml-pa4-datasets](https://github.com/AbDu11aHHH/atml-pa4-datasets) @ `6a0a9ec`), runs all conditions
  and writes `/kaggle/working/results.zip`.
- CPU self-test: `python scripts/smoke_task1.py` (tiny random model; checks the code path only).
- Pinned: `transformers==4.57.1`, `huggingface_hub==0.36.2`, `datasets>=3,<5`; torch from the Kaggle image
  (exact versions are saved in `results/task1/environment.json` and `pip_freeze.txt`).

## Task 2: attention and context memory

- Notebook: `notebooks/task2_attention_memory.ipynb` (Kaggle GPU T4 x2, Internet on, Save & Run All). Part B
  (MQAR training) runs as a separate process on the second GPU (`python -m pa4.task2.mqar_train`); Parts A
  and C run on the first. Outputs: `results.zip` (`results/task2/`) and `task2_checkpoints.zip`.
- CPU self-test: `python scripts/smoke_task2.py atml-pa4-datasets` (tiny settings; checks the code path only).
- Uses only bundled course data (MQAR splits and generator, KV retrieval cases) and Qwen2.5-1.5B-Instruct.

## Task 3: draft-model distillation for speculative decoding

- Notebook: `notebooks/task3_speculative_distillation.ipynb` (Kaggle GPU T4 x2, Internet on, Save & Run All).
  Every stage runs as a subprocess pinned to one GPU (`python -m pa4.task3.distill`, `python -m pa4.task3.run
  --stage validate|post_train|bench`); all timing runs alone on GPU 0. It also builds the supplied prefix banks
  (`setup_data.py --prefix-banks`). Outputs: `results.zip` (`results/task3/`) and `task3_checkpoints.zip`
  (LoRA adapters, teacher-rollout pool).
- CPU self-test: `python scripts/smoke_task3.py atml-pa4-datasets` (tiny random models; the toy sampler tests are
  real, everything else only checks the code path).
- Models: Qwen2.5-1.5B-Instruct (target/teacher), Qwen2.5-0.5B-Instruct (draft/student, LoRA on q/k/v/o).

## Attribution

The HellaSwag formatting and the context/continuation tokenization follow lm-evaluation-harness
(`hellaswag` task and `HFLM._encode_pair`), re-implemented in `pa4/task1/data.py`. Wanda, AWQ and OWL
are re-implemented from their papers; no code from their repositories is copied.

Task 2: the online-softmax tiling and recomputation backward follow FlashAttention (Dao et al., 2022); the
linear attention recurrence follows Katharopoulos et al. (2020); the delta-rule chunked form follows Yang et
al. (2024, "Parallelizing Linear Transformers with the Delta Rule over Sequence Length"); question-aware
retention is a simplified SnapKV-inspired policy and the channel-wise-key layout follows KIVI. All are
re-implemented; the MQAR generator and data are the course's (`atml-pa4-datasets`).

Task 3: exact speculative sampling follows Leviathan et al. (2023); the forward-KL policy distillation follows
DistillSpec (Zhou et al., 2024) and on-policy distillation (Agarwal et al., 2024); LoRA follows Hu et al. (2022).
All are re-implemented (no PEFT or other reference code); the prefix-bank script and data are the course's.
