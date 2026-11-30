"""KV-cache quantization with real bit packing, and the byte accounting of every cache policy.

Quantizer (fixed for every layout): groups of 64 elements, asymmetric uniform b-bit, FP16 scale
s = (max - min) / (2^b - 1) and FP16 offset = min (a floating offset, no integer zero-point);
code = clamp(round_half_even((x - offset) / s), 0, 2^b - 1); dequantised x_hat = code * s + offset, using
the stored FP16 s and offset. Codes are packed LSB-first into uint8 (2 per byte at INT4, 4 at INT2).

Layouts on one layer's K or V of shape [Hkv, n, dh], n a multiple of 64:
  token-wise    each token's dh vector split into dh/64 groups of 64 contiguous channels
  channel-wise  each channel's values over 64 consecutive (retained) tokens form a group (KIVI-style keys)
Only complete 64-token blocks are quantized; trailing tokens stay FP16 (both layouts)."""
from __future__ import annotations

import torch

G = 64


def quantize_groups(x, bits):
    """x [..., 64] -> (codes uint8 [..., 64], scale fp16 [...], offset fp16 [...])."""
    xf = x.float()
    mn, mx = xf.amin(-1), xf.amax(-1)
    scale = ((mx - mn) / (2 ** bits - 1)).half()
    off = mn.half()
    s = scale.float(); s = torch.where(s > 0, s, torch.ones_like(s))
    codes = torch.round((xf - off.float()[..., None]) / s[..., None]).clamp_(0, 2 ** bits - 1).to(torch.uint8)
    return codes, scale, off


def dequantize_groups(codes, scale, off, dtype=torch.float16):
    return (codes.float() * scale.float()[..., None] + off.float()[..., None]).to(dtype)


def pack(codes, bits):
    """uint8 codes [..., 64] -> uint8 [..., 64*bits/8], LSB-first."""
    per = 8 // bits
    c = codes.reshape(*codes.shape[:-1], -1, per).to(torch.int32)
    shifts = torch.arange(per, device=codes.device, dtype=torch.int32) * bits
    return (c << shifts).sum(-1).to(torch.uint8)


def unpack(packed, bits):
    per = 8 // bits
    shifts = torch.arange(per, device=packed.device, dtype=torch.int32) * bits
    c = (packed.to(torch.int32)[..., None] >> shifts) & (2 ** bits - 1)
    return c.reshape(*packed.shape[:-1], -1).to(torch.uint8)


def to_groups(x, layout):
    """[Hkv, n, dh] -> [..., 64] groups (n % 64 == 0, dh % 64 == 0)."""
    H, n, dh = x.shape
    if layout == 'token':
        return x.reshape(H, n, dh // G, G)
    return x.reshape(H, n // G, G, dh).permute(0, 1, 3, 2)               # [H, n/64, dh, 64]


def from_groups(g, layout, shape):
    H, n, dh = shape
    if layout == 'token':
        return g.reshape(H, n, dh)
    return g.permute(0, 1, 3, 2).reshape(H, n, dh)


class PackedBlock:
    """One quantized [Hkv, n, dh] tensor: packed payload + FP16 scale + FP16 offset."""

    def __init__(self, x, bits, layout):
        self.bits, self.layout, self.shape = bits, layout, tuple(x.shape)
        codes, self.scale, self.offset = quantize_groups(to_groups(x, layout), bits)
        self.payload = pack(codes, bits)

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.payload, self.scale, self.offset))

    def dequantize(self, dtype=torch.float16):
        return from_groups(dequantize_groups(unpack(self.payload, self.bits), self.scale, self.offset, dtype),
                           self.layout, self.shape)


def fake_quant(x, bits, layout):
    """Quantize-dequantize through the packed format (used for blocks completed during decoding)."""
    return PackedBlock(x, bits, layout).dequantize(x.dtype)


def roundtrip_check(dev):
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(2, 128, 128, generator=g) * 3).to(dev, torch.float16)
    res = {}
    for bits in (2, 4):
        for layout in ('token', 'channel'):
            codes, s, o = quantize_groups(to_groups(x, layout), bits)
            assert torch.equal(unpack(pack(codes, bits), bits), codes)
            pb = PackedBlock(x, bits, layout)
            ref = from_groups(dequantize_groups(codes, s, o), layout, x.shape)
            assert torch.equal(pb.dequantize(), ref)
            res[f'int{bits}_{layout}'] = dict(pack_roundtrip=True, nbytes=pb.nbytes(),
                                              rel_err=float((pb.dequantize().float() - x.float()).norm() / x.float().norm()))
    return res


# ---- byte accounting (whole cache: n_layers x Hkv x dh channels for K and for V) -----------------------------
def n_channels(mc):
    """2 * n_layers * Hkv * dh stored KV channels."""
    return 2 * mc['n_layers'] * mc['n_kv_heads'] * mc['head_dim']


def bytes_fp16(mc, L):
    return n_channels(mc) * 2 * L


def bytes_quant(mc, L, bits):
    """M_b(L) = 2 n_l Hkv dh [floor(L/64) (64 b/8 + 4) + 2 (L mod 64)]."""
    return n_channels(mc) * ((L // G) * (G * bits // 8 + 4) + 2 * (L % G))


def bytes_evict(mc, m, shared_indices, index_bytes):
    """m FP16 positions per (layer, KV head); index list stored once (shared) or per (layer, KV head)."""
    n_lists = 1 if shared_indices else mc['n_layers'] * mc['n_kv_heads']
    return n_channels(mc) * 2 * m + n_lists * m * index_bytes


def bytes_hybrid(mc, L, g, bits, index_bytes):
    """g complete 64-token low-bit groups per channel; the other L - 64 g positions FP16, their positions stored
    per (layer, KV head)."""
    f = L - G * g
    return n_channels(mc) * (g * (G * bits // 8 + 4) + 2 * f) + mc['n_layers'] * mc['n_kv_heads'] * f * index_bytes


def max_evict_positions(mc, L, budget, shared, index_bytes, floor):
    m = min(L, budget // (n_channels(mc) * 2))
    while m > 0 and bytes_evict(mc, m, shared, index_bytes) > budget:
        m -= 1
    return max(m, min(floor, L))


def min_hybrid_groups(mc, L, budget, bits, index_bytes, floor_fp16):
    """Fewest low-bit groups (= most FP16 positions) whose total bytes fit the budget, keeping >= floor FP16."""
    g_max = (L - min(floor_fp16, L)) // G
    for g in range(0, g_max + 1):
        if bytes_hybrid(mc, L, g, bits, index_bytes) <= budget:
            return g
    return g_max
