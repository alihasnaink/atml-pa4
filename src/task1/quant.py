"""Group-wise asymmetric uniform quantizer, bit packing, and storage accounting for every format."""
from __future__ import annotations

import torch


def quant_groupwise(W, bits, gs=128):
    """Asymmetric uniform quantizer over groups of `gs` consecutive input columns of each output row.
    scale = (max - min)/(2^b - 1), stored FP16 (and used as stored); zero = round(-min/scale) clipped to
    [0, 2^b - 1], stored uint8; q = clip(round(w/scale) + zero, 0, 2^b - 1); w_hat = scale * (q - zero).
    torch.round rounds half to even. A partial last group is padded by repeating the row's last weight,
    which leaves its min/max unchanged. Returns (w_hat fp32, codes uint8, scale fp16, zero uint8)."""
    W = W.float()
    d_out, d_in = W.shape
    ng = -(-d_in // gs); pad = ng * gs - d_in
    Wp = torch.cat([W, W[:, -1:].expand(d_out, pad)], 1) if pad else W
    G = Wp.reshape(d_out, ng, gs)
    qmax = 2 ** bits - 1
    wmin, wmax = G.amin(-1, keepdim=True), G.amax(-1, keepdim=True)
    scale = ((wmax - wmin) / qmax).clamp(min=1e-6).half().float()
    zero = torch.round(-wmin / scale).clamp(0, qmax)
    q = (torch.round(G / scale) + zero).clamp(0, qmax)
    deq = ((q - zero) * scale).reshape(d_out, ng * gs)[:, :d_in]
    return (deq, q.to(torch.uint8).reshape(d_out, ng * gs), scale.reshape(d_out, ng).half(),
            zero.to(torch.uint8).reshape(d_out, ng))


def pack_bits(q, bits, chunk=1 << 22):
    """Pack a 1-D uint8 code tensor into an LSB-first bitstream, zero-padded to a whole byte."""
    shifts = torch.arange(bits, device=q.device, dtype=torch.uint8)
    stream = ((q[:, None] >> shifts) & 1).reshape(-1)
    pad = (-stream.numel()) % 8
    if pad:
        stream = torch.cat([stream, stream.new_zeros(pad)])
    b8 = stream.view(-1, 8)
    pw = 2 ** torch.arange(8, device=q.device, dtype=torch.int32)
    out = torch.empty(b8.shape[0], dtype=torch.uint8, device=q.device)
    for i in range(0, b8.shape[0], chunk):
        out[i:i + chunk] = (b8[i:i + chunk].to(torch.int32) * pw).sum(1).to(torch.uint8)
    return out


def unpack_bits(p, bits, n):
    sh8 = torch.arange(8, device=p.device, dtype=torch.uint8)
    bs = ((p[:, None] >> sh8) & 1).reshape(-1)[: n * bits].view(n, bits).to(torch.int32)
    return (bs * 2 ** torch.arange(bits, device=p.device, dtype=torch.int32)).sum(1).to(torch.uint8)


def pack_verify(q, bits, scale, zero):
    """Pack the codes, check the byte count and a bit-exact round trip, and report serialized bytes."""
    flat = q.reshape(-1)
    packed = pack_bits(flat, bits)
    assert packed.numel() == -(-flat.numel() * bits // 8)
    assert torch.equal(unpack_bits(packed, bits, flat.numel()), flat), 'pack/unpack mismatch'
    return dict(packed_bytes=int(packed.numel()), scale_bytes=int(scale.numel() * 2),
                zero_bytes=int(zero.numel()), n_groups=int(scale.numel()))


def q_bytes(shape, bits, gs=128):
    """Analytic serialized bytes of one matrix: packed codes + 2-byte scale + 1-byte zero per group."""
    d_out, d_in = shape
    ng = d_out * -(-d_in // gs)
    return -(-ng * gs * bits // 8) + 3 * ng


# ---- storage summaries ------------------------------------------------------------------------------
def storage_fp16(ws):
    return dict(format='dense FP16', eligible_bytes=2 * ws.n_elig, total_bytes=2 * ws.n_elig + ws.nonelig_bytes,
                bits_per_eligible=16.0)


def storage_sparse(ws, nnz):
    """Specified unstructured format: 1 mask bit per eligible weight + 16 bits per nonzero, byte-padded
    per matrix; non-eligible parameters stay FP16."""
    e = sum(-(-ws.n_p[k] // 8) + 2 * nnz[k] for k in ws.keys)
    return dict(format='1-bit mask per eligible weight + FP16 per nonzero (byte-padded per matrix)',
                eligible_bytes=e, total_bytes=e + ws.nonelig_bytes, bits_per_eligible=8 * e / ws.n_elig,
                dense_fp16_eligible_bytes=2 * ws.n_elig, dense_fp16_total_bytes=2 * ws.n_elig + ws.nonelig_bytes)


def storage_24(ws, nnz):
    e = sum(-(-(ws.n_p[k] // 4) * (2 * 16 + 2 * 2) // 8) for k in ws.keys)
    return dict(format='2:4 compressed: 2 FP16 values + 2x2-bit indices per group of 4', eligible_bytes=e,
                total_bytes=e + ws.nonelig_bytes, bits_per_eligible=8 * e / ws.n_elig,
                generic_bitmask_format=storage_sparse(ws, nnz), dense_fp16_eligible_bytes=2 * ws.n_elig)


def storage_quant(ws, layer_log, awq):
    pb = sb = zb = ab = 0; wbits = 0
    for e in layer_log['layers']:
        for s, d in e['proj'].items():
            pb += d['packed_bytes']; sb += d['scale_bytes']; zb += d['zero_bytes']
            ab += d.get('awq_scale_bytes', 0)
            wbits += d['bits'] * ws.n_p[f"{e['layer']}.{s}"]
    eb = pb + sb + zb + ab
    return dict(format=f'packed b-bit codes + FP16 scale + uint8 zero per {ws.gs}-group'
                       + (' + FP16 o_proj AWQ input scales' if awq else ''),
                packed_code_bytes=pb, scale_bytes=sb, zero_bytes=zb, awq_scale_bytes=ab, eligible_bytes=eb,
                total_bytes=eb + ws.nonelig_bytes, nominal_weight_bits=wbits / ws.n_elig,
                bits_per_eligible=8 * eb / ws.n_elig, dense_fp16_total_bytes=2 * ws.n_elig + ws.nonelig_bytes)


def q2_budget(ws, bits):
    """Serialized eligible bytes of the uniform AWQ-style model at `bits` (Q3 budget)."""
    return sum(q_bytes(ws.shapes[k], bits, ws.gs) for k in ws.keys) + ws.o_scale_bytes
