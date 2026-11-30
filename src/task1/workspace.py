"""The Workspace holds the model, its eligible-weight index, the pristine checkpoint copy, the fixed data
and the output folder. Every other Task 1 module takes a Workspace instead of using globals."""
from __future__ import annotations

import random
from pathlib import Path

import torch

from ..common import jdump, alloc_mib, free_mem
from .arch import PROJ, SHORT, K, get_w

SUBDIRS = ['conditions', 'per_example', 'layer_errors', 'probe', 'selection', 'candidates_posthoc',
           'tables', 'figures', 'qualitative']


class Workspace:
    def __init__(self, cfg, out, device=None):
        self.cfg = cfg
        self.out = Path(out)
        self.dev = device or torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.dtype = getattr(torch, cfg['dtype'])
        self.gs = cfg['group_size']
        self.smoke = cfg['mode'] == 'smoke'
        self.results = {}
        self.stage_times = {}
        self.state = {}
        for sub in SUBDIRS:
            (self.out / sub).mkdir(parents=True, exist_ok=True)

    # ---- model ----------------------------------------------------------------------------------
    def load_model(self, revision=None):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        mid = self.cfg['model_id']
        if self.smoke:
            from transformers import Qwen2Config
            self.tok = AutoTokenizer.from_pretrained(mid)
            torch.manual_seed(self.cfg['seed'])
            c = Qwen2Config(vocab_size=151936, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                            tie_word_embeddings=True)
            self.model = AutoModelForCausalLM.from_config(c, attn_implementation='sdpa', dtype=self.dtype)
        else:
            self.tok = AutoTokenizer.from_pretrained(mid, revision=revision)
            self.model = AutoModelForCausalLM.from_pretrained(
                mid, revision=revision, dtype=self.dtype, attn_implementation=self.cfg['attn_implementation'])
        self.model.to(self.dev).eval()
        self.revision = revision
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self._index()
        return self

    def _index(self):
        m = self.model
        self.layers = m.model.layers
        self.L = len(self.layers)
        self.keys = [K(li, p) for li in range(self.L) for p in PROJ]
        self.shapes = {K(li, p): tuple(get_w(self.layers[li], p).shape) for li in range(self.L) for p in PROJ}
        self.n_p = {k: s[0] * s[1] for k, s in self.shapes.items()}
        self.n_elig = sum(self.n_p.values())

        # Enumeration and tied-weight tests.
        lin = {n for n, mod in self.layers.named_modules() if isinstance(mod, torch.nn.Linear)}
        assert lin == {f'{li}.{p}' for li in range(self.L) for p in PROJ}, 'unexpected Linear set'
        tied = m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()
        assert tied == bool(m.config.tie_word_embeddings), 'tie flag and storage disagree'
        uniq = {}
        for n, prm in m.named_parameters(remove_duplicate=False):
            uniq.setdefault(prm.data_ptr(), prm)
        elig = {get_w(self.layers[li], p).data_ptr() for li in range(self.L) for p in PROJ}
        total = sum(p.numel() for p in uniq.values())
        self.nonelig_params = sum(p.numel() for ptr, p in uniq.items() if ptr not in elig)
        assert total == self.n_elig + self.nonelig_params
        self.nonelig_bytes = 2 * self.nonelig_params            # kept in FP16
        self.hidden = m.config.hidden_size
        self.o_scale_bytes = self.L * self.hidden * 2           # AWQ explicit FP16 o_proj input scales

        self.facts = dict(
            model_id=self.cfg['model_id'], revision=self.revision, n_layers=self.L, hidden=self.hidden,
            intermediate=m.config.intermediate_size, n_heads=m.config.num_attention_heads,
            n_kv_heads=m.config.num_key_value_heads, vocab=m.config.vocab_size, tied_embeddings=tied,
            eligible_projections=len(self.keys), eligible_params=self.n_elig,
            non_eligible_params=self.nonelig_params, total_unique_params=total,
            shapes={SHORT[p]: self.shapes[K(0, p)] for p in PROJ},
            attn_implementation=m.config._attn_implementation, dtype=str(self.dtype),
            weights_allocated_MiB=alloc_mib(self.dev))
        jdump(self.facts, self.out / 'model_facts.json')

        self.base_sd = {k: v.detach().to('cpu', copy=True) for k, v in m.state_dict().items()}
        self.sd_ref = m.state_dict()                              # live references to the parameters

    def restore(self):
        """Return to the unchanged checkpoint and verify every tensor bit-for-bit."""
        self.model.load_state_dict(self.base_sd, strict=True)
        for k, v in self.model.state_dict().items():
            assert torch.equal(v, self.base_sd[k].to(self.dev)), f'restore mismatch {k}'
        free_mem(self.dev)

    def restore_block(self, li):
        pre = f'model.layers.{li}.'
        for k, v in self.base_sd.items():
            if k.startswith(pre):
                self.sd_ref[k].copy_(v.to(self.dev))

    def count_nnz(self):
        return {K(li, p): int((get_w(self.layers[li], p) != 0).sum()) for li in range(self.L) for p in PROJ}

    # ---- data -----------------------------------------------------------------------------------
    def attach_data(self, rows):
        """rows: dict from data.load_public / data.synthetic. Builds token tensors, HellaSwag items,
        the latency prompt and the continuation prompts, and saves the selection IDs."""
        from .data import build_hs_items
        cfg = self.cfg
        self.data_rows = rows
        self.calib = torch.tensor([r['token_ids'] for r in rows['calib']], dtype=torch.long)
        assert self.calib.shape[0] % cfg['calib_bs'] == 0
        self.calib_wins = [r['token_ids'] for r in rows['calib']]
        self.dev_wins = [r['token_ids'] for r in rows['dev']]
        self.wiki_wins = [r['token_ids'] for r in rows['wiki']]
        self.c4_wins = [r['token_ids'] for r in rows['c4val']]
        self.hs_items = build_hs_items(self.tok, rows['hellaswag'][:cfg['hs_full']])
        lat = []
        for w in self.wiki_wins:
            lat.extend(w)
            if len(lat) >= max(cfg['prefill_lens']): break
        self.lat_ids = torch.tensor(lat[:max(cfg['prefill_lens'])], dtype=torch.long)[None]
        assert self.lat_ids.shape[1] == max(cfg['prefill_lens']), 'not enough tokens for latency prompt'
        self.cont_prompts = [w[:cfg['continuation_prompt_tokens']] for w in self.wiki_wins
                             if len(w) >= 64][:cfg['n_continuations']]
        jdump(dict(
            calibration=dict(source='allenai/c4 en train', n=len(rows['calib']), tokens_per_seq=512,
                             source_rows=[r['source_row'] for r in rows['calib']]),
            development=dict(source='allenai/c4 en train, disjoint from calibration', n=len(rows['dev']),
                             source_rows=[r['source_row'] for r in rows['dev']]),
            wikitext2_test=dict(n_windows=len(self.wiki_wins), scored_tokens=sum(len(w) - 1 for w in self.wiki_wins),
                                windows=[[r['source_row'], r['token_offset'], len(r['token_ids'])] for r in rows['wiki']]),
            c4_validation=dict(n_windows=len(self.c4_wins), scored_tokens=sum(len(w) - 1 for w in self.c4_wins),
                               windows=[[r['source_row'], r['token_offset'], len(r['token_ids'])] for r in rows['c4val']]),
            hellaswag=dict(n=len(self.hs_items), diagnostic_n=cfg['hs_diag'],
                           orders=[it['order'] for it in self.hs_items],
                           row_index=[r['source_row_index'] for r in rows['hellaswag'][:cfg['hs_full']]]),
            source_revisions=rows.get('revisions'), data_repo_commit=rows.get('data_repo_commit'),
        ), self.out / 'data_selection.json')
        return self
