"""Part B model: a 2-block pre-norm decoder (hidden 128, 4 heads x 32, 4x GELU MLP, learned token embeddings,
sinusoidal positions, 256-token vocabulary). Only the attention operator differs between architectures.

Attention operators on q, k, v of shape [B, H, T, dh]:
  dense     causal softmax (SDPA, is_causal)
  window    causal sliding window j in [i-W+1, i] (SDPA + explicit dense boolean mask: a correctness
            implementation, not an efficient sparse kernel)
  localdil  heads 0-1: the preceding W positions; heads 2-3: offsets {0, 4, ..., 4(n-1)} (dense boolean mask)
  linear    causal ELU+1 linear attention. Training form: masked quadratic phi(Q)phi(K)^T (exactly equal to the
            recurrence, checked); inference sweep: chunked recurrence with an O(T) state
  delta     intervention (B3): delta-rule linear attention, S_t = S_{t-1} + beta_t k_t (v_t - S_{t-1}^T k_t)^T,
            phi = ELU+1 then L2 normalisation of q and k, beta_t = sigmoid(W_beta x_t) per head; chunked
            (WY / UT-transform) form, checked against the sequential recurrence
Test-time-only variants of a trained dense model: 'dense' with mask='window' or topk=k."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- masks -------------------------------------------------------------------------------------------
def window_allow(T, W, dev):
    i = torch.arange(T, device=dev)[:, None]; j = torch.arange(T, device=dev)[None, :]
    return (j <= i) & (j > i - W)


def dilated_allow(T, step, n, dev):
    i = torch.arange(T, device=dev)[:, None]; j = torch.arange(T, device=dev)[None, :]
    off = i - j
    return (off >= 0) & (off % step == 0) & (off <= step * (n - 1))


def localdil_allow(T, H, W, step, n, dev):
    """[H, T, T]: first half of the heads local, second half dilated."""
    loc, dil = window_allow(T, W, dev), dilated_allow(T, step, n, dev)
    return torch.stack([loc if h < H // 2 else dil for h in range(H)])


# ---- linear attention ---------------------------------------------------------------------------------
def phi(x):
    return F.elu(x) + 1.0


def linear_attn_quadratic(q, k, v, eps):
    fq, fk = phi(q), phi(k)
    T = q.shape[-2]
    a = torch.matmul(fq, fk.transpose(-1, -2)) * torch.ones(T, T, device=q.device).tril()
    return torch.matmul(a, v) / (a.sum(-1, keepdim=True) + eps)


def linear_attn_recurrent(q, k, v, eps):
    """Reference recurrence S_t = S_{t-1} + phi(k_t) v_t^T, z_t = z_{t-1} + phi(k_t)."""
    fq, fk = phi(q), phi(k)
    B, H, T, d = q.shape
    S = q.new_zeros(B, H, d, v.shape[-1]); z = q.new_zeros(B, H, d); out = []
    for t in range(T):
        S = S + fk[:, :, t, :, None] * v[:, :, t, None, :]; z = z + fk[:, :, t]
        num = torch.einsum('bhd,bhde->bhe', fq[:, :, t], S)
        out.append(num / ((fq[:, :, t] * z).sum(-1, keepdim=True) + eps))
    return torch.stack(out, dim=2)


def linear_attn_chunked(q, k, v, eps, chunk=64):
    """O(T) memory: per chunk, intra-chunk masked quadratic term plus the carried state (S, z)."""
    fq, fk = phi(q), phi(k)
    B, H, T, d = q.shape
    S = q.new_zeros(B, H, d, v.shape[-1]); z = q.new_zeros(B, H, d, 1); out = []
    for c0 in range(0, T, chunk):
        Q, K, V = fq[:, :, c0:c0 + chunk], fk[:, :, c0:c0 + chunk], v[:, :, c0:c0 + chunk]
        C = Q.shape[-2]
        a = torch.matmul(Q, K.transpose(-1, -2)) * torch.ones(C, C, device=q.device).tril()
        num = torch.matmul(Q, S) + torch.matmul(a, V)
        den = torch.matmul(Q, z) + a.sum(-1, keepdim=True)
        out.append(num / (den + eps))
        S = S + torch.matmul(K.transpose(-1, -2), V); z = z + K.sum(-2, keepdim=True).transpose(-1, -2)
    return torch.cat(out, dim=2)


# ---- delta rule ------------------------------------------------------------------------------------------
def _delta_qk(q, k):
    return F.normalize(phi(q), dim=-1), F.normalize(phi(k), dim=-1)


def delta_recurrent(q, k, v, beta):
    """Reference: S_t = S_{t-1} + beta_t k_t (v_t - S_{t-1}^T k_t)^T, o_t = S_t^T q_t. beta: [B, H, T]."""
    q, k = _delta_qk(q, k)
    B, H, T, d = q.shape
    S = q.new_zeros(B, H, d, v.shape[-1]); out = []
    for t in range(T):
        kt, vt, bt = k[:, :, t], v[:, :, t], beta[:, :, t, None]
        u = bt * (vt - torch.einsum('bhde,bhd->bhe', S, kt))
        S = S + kt[..., :, None] * u[..., None, :]
        out.append(torch.einsum('bhde,bhd->bhe', S, q[:, :, t]))
    return torch.stack(out, dim=2)


def delta_chunked(q, k, v, beta, chunk=32):
    """Chunkwise form: within a chunk, U' = T (V - K S0) with T = (I + tril(diag(beta) K K^T, -1))^-1 diag(beta);
    O = Q S0 + (Q K^T * M_incl) U'; S_end = S0 + K^T U'. Exactly equal to the recurrence (checked)."""
    q, k = _delta_qk(q, k)
    B, H, T, d = q.shape
    S = q.new_zeros(B, H, d, v.shape[-1]); out = []
    for c0 in range(0, T, chunk):
        Q, K, V, b = q[:, :, c0:c0 + chunk], k[:, :, c0:c0 + chunk], v[:, :, c0:c0 + chunk], beta[:, :, c0:c0 + chunk]
        C = Q.shape[-2]
        eye = torch.eye(C, device=q.device, dtype=q.dtype)
        A = torch.tril(b[..., :, None] * torch.matmul(K, K.transpose(-1, -2)), diagonal=-1)
        rhs = b[..., :, None] * (V - torch.matmul(K, S))
        U = torch.linalg.solve_triangular(eye + A, rhs, upper=False, unitriangular=True)
        out.append(torch.matmul(Q, S) + torch.matmul(torch.matmul(Q, K.transpose(-1, -2)) * eye.new_ones(C, C).tril(), U))
        S = S + torch.matmul(K.transpose(-1, -2), U)
    return torch.cat(out, dim=2)


# ---- explicit dense attention with optional top-k (test-time control) ------------------------------------
def dense_topk(q, k, v, topk):
    T = q.shape[-2]
    s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=q.device).tril(), float('-inf'))
    kk = min(topk, T)
    thr = s.topk(kk, dim=-1).values[..., -1:]                           # k-th largest admissible score
    s = s.masked_fill(s < thr, float('-inf'))                           # rows with < k admissible keep all of them
    return torch.matmul(torch.softmax(s, dim=-1), v)


# ---- model ------------------------------------------------------------------------------------------------
def sinusoidal(T, d):
    pos = torch.arange(T)[:, None].float(); i = torch.arange(0, d, 2).float()
    ang = pos / torch.pow(10000.0, i / d)
    pe = torch.zeros(T, d); pe[:, 0::2] = torch.sin(ang); pe[:, 1::2] = torch.cos(ang)
    return pe


class Attention(nn.Module):
    def __init__(self, cfg, arch):
        super().__init__()
        d, H = cfg['b_d'], cfg['b_heads']
        self.cfg, self.arch, self.H, self.dh = cfg, arch, H, d // H
        self.qkv = nn.Linear(d, 3 * d); self.out = nn.Linear(d, d)
        self.beta = nn.Linear(d, H) if arch == 'delta' else None
        self.test_mask, self.test_topk = None, None                      # test-time-only controls (dense models)
        self.linear_form = 'quadratic'                                  # 'chunked' in the inference sweep

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        c, a = self.cfg, self.arch
        if a == 'dense' and self.test_topk:
            o = dense_topk(q, k, v, self.test_topk)
        elif a == 'dense' and self.test_mask == 'window':
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=window_allow(T, c['b_window'], x.device))
        elif a == 'dense':
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif a == 'window':
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=window_allow(T, c['b_window'], x.device))
        elif a == 'localdil':
            m = localdil_allow(T, self.H, c['b_window'], c['b_dil_step'], c['b_dil_n'], x.device)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=m[None])
        elif a == 'linear':
            o = (linear_attn_chunked(q, k, v, c['b_eps']) if self.linear_form == 'chunked'
                 else linear_attn_quadratic(q, k, v, c['b_eps']))
        elif a == 'delta':
            beta = torch.sigmoid(self.beta(x)).transpose(1, 2)          # [B, H, T]
            o = delta_chunked(q, k, v, beta, c['b_delta_chunk'])
        else:
            raise ValueError(a)
        return self.out(o.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, cfg, arch):
        super().__init__()
        d = cfg['b_d']
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(cfg, arch)
        self.mlp = nn.Sequential(nn.Linear(d, cfg['b_mlp_mult'] * d), nn.GELU(), nn.Linear(cfg['b_mlp_mult'] * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    """Logits over the 64 value IDs (128..191) at every position; the loss uses only the query positions."""

    def __init__(self, cfg, arch, max_T=8192):
        super().__init__()
        d = cfg['b_d']
        self.cfg, self.arch = cfg, arch
        self.emb = nn.Embedding(cfg['b_vocab'], d)
        self.register_buffer('pe', sinusoidal(max_T, d), persistent=False)
        self.blocks = nn.ModuleList([Block(cfg, arch) for _ in range(cfg['b_layers'])])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg['b_n_values'])

    def forward_embeddings(self, x):
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))

    def forward(self, tokens):
        T = tokens.shape[1]
        return self.forward_embeddings(self.emb(tokens) + self.pe[:T])

    def set_test_control(self, mask=None, topk=None):
        for b in self.blocks:
            b.attn.test_mask, b.attn.test_topk = mask, topk

    def set_linear_form(self, form):
        for b in self.blocks:
            b.attn.linear_form = form


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def operator_checks(cfg, dev):
    """Numerical equivalence of the training forms with their reference recurrences (saved to disk)."""
    g = torch.Generator().manual_seed(cfg['seed'])
    B, H, T, d = 2, cfg['b_heads'], 96, cfg['b_d'] // cfg['b_heads']
    q, k, v = (torch.randn(B, H, T, d, generator=g, dtype=torch.float64).to(dev) for _ in range(3))
    beta = torch.sigmoid(torch.randn(B, H, T, generator=g, dtype=torch.float64)).to(dev)
    eps = cfg['b_eps']
    lin_r = linear_attn_recurrent(q, k, v, eps)
    res = dict(
        linear_quadratic_vs_recurrent=float((linear_attn_quadratic(q, k, v, eps) - lin_r).abs().max()),
        linear_chunked_vs_recurrent=float((linear_attn_chunked(q, k, v, eps, chunk=32) - lin_r).abs().max()),
        delta_chunked_vs_recurrent=float((delta_chunked(q, k, v, beta, chunk=32) - delta_recurrent(q, k, v, beta)).abs().max()),
        dtype='float64', T=T)
    # top-k with k >= T must equal dense causal attention
    dense = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    res['topk_full_vs_dense'] = float((dense_topk(q, k, v, T) - dense).abs().max())
    res['all_ok'] = all(res[x] < 1e-8 for x in res if x.endswith(('recurrent', 'dense')))
    return res
