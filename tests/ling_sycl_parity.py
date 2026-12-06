#!/usr/bin/env python3
"""Generate a deterministic PyTorch fixture for the native Ling SYCL seam tests."""

import argparse
import array
import math
import struct
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def kda(emit):
    h, d, steps = 32, 128, 5
    shape = (steps, h, d)
    q, k, v = [torch.randn(shape) * 0.5 for _ in range(3)]
    f = torch.randn(shape)
    beta = torch.randn((steps, h))
    gate = torch.randn(shape)
    a_log = torch.rand(h) * 2.4
    bias = torch.randn((h, d)) * 0.4
    conv = torch.randn((3, h, d, 4)) * 0.7
    norm = torch.rand(d) + 0.5
    emit(q, k, v, f, beta, gate, a_log, bias, conv, norm)

    def convolve(x, w):
        # Depthwise convolution with three initial zero-history rows.
        xs = x.double().view(steps, h * d).T.unsqueeze(0)
        ws = w.double().reshape(h * d, 1, 4)
        y = F.conv1d(F.pad(xs, (3, 0)), ws, groups=h * d)
        return F.silu(y[0].T.reshape(shape))

    cq, ck, cv = [convolve(x, weights) for x, weights in zip((q, k, v), conv)]
    cq = cq / torch.sqrt(cq.square().sum(-1, keepdim=True) + 1e-6) / math.sqrt(d)
    ck = ck / torch.sqrt(ck.square().sum(-1, keepdim=True) + 1e-6)
    decay = torch.exp(-5 * torch.sigmoid(a_log.double().exp()[None, :, None] *
                                         (f.double() + bias.double())))
    state = torch.zeros((h, d, d), dtype=torch.float64)
    outputs = []
    for t in range(steps):
        state = state * decay[t, :, :, None]
        value = cv[t] - torch.einsum("hkv,hk->hv", state, ck[t])
        delta = value * beta[t].double().sigmoid()[:, None]
        state = state + ck[t, :, :, None] * delta[:, None, :]
        out = torch.einsum("hkv,hk->hv", state, cq[t])
        output = F.rms_norm(out, (d,), norm.double(), eps=1e-6) * gate[t].double().sigmoid()
        outputs.append(output)
    emit(torch.stack(outputs), state)


def mla(emit):
    # Exercise more than one softmax partition and cache the key at pos=258.
    h, nope, pe, latent, tokens = 32, 128, 64, 512, 259
    q = torch.randn((h, nope + pe)) * 0.4
    kv = torch.randn((tokens, latent + pe)) * 0.5
    norm = torch.rand(latent) + 0.5
    wk = torch.randn((h, nope, latent)) * 0.06
    wv = torch.randn((h, 128, latent)) * 0.06
    gate = torch.randn(h)
    q_abs = torch.einsum("hn,hnr->hr", q[:, :nope].double(), wk.double())
    emit(q, kv[-1], norm, q_abs, wv, gate)

    def rotate(x, positions):
        angle = positions.double()[..., None] * 6e6 ** (-torch.arange(0, pe, 2, dtype=torch.float64) / pe)
        even, odd = x.double()[..., 0::2], x.double()[..., 1::2]
        c, s = angle.cos(), angle.sin()
        return torch.stack((even * c - odd * s, odd * c + even * s), dim=-1).flatten(-2)

    latent_rows = F.rms_norm(kv[:, :latent].double(), (latent,), norm.double(), eps=1e-6)
    key_rope = rotate(kv[:, latent:], torch.arange(tokens))
    query_rope = rotate(q[:, nope:], torch.tensor(tokens - 1))
    cache = torch.cat((latent_rows, key_rope), dim=-1)
    # Reference evaluates the non-absorbed score with materialized K.
    k_nope = torch.einsum("tn,hdn->htd", latent_rows, wk.double())
    score = torch.einsum("hd,htd->ht", q[:, :nope].double(), k_nope)
    score += torch.einsum("hd,td->ht", query_rope, key_rope)
    prob = torch.softmax(score / math.sqrt(nope + pe), dim=-1)
    ctx = prob @ latent_rows
    value = torch.einsum("ht,htv->hv", prob, torch.einsum("hnr,tr->htn", wv.double(), latent_rows))
    emit(cache, query_rope, ctx, value * gate.double().sigmoid()[:, None])


def moe(emit):
    width, inter, experts, top = 96, 65, 512, 8
    x = (torch.randint(-16, 17, (width,)) / 16.0).float()
    router = torch.randn((experts, width)) * 0.12
    bias = torch.randn(experts) * 0.13
    logits = router @ x
    probs = logits.sigmoid()
    scores = probs + bias
    group_score = scores.reshape(8, 64).topk(2, dim=-1).values.sum(dim=-1)
    groups = group_score.topk(4).indices
    active = torch.zeros(8, dtype=torch.bool)
    active[groups] = True
    ids = scores.masked_fill(~active.repeat_interleave(64), -torch.inf).topk(top).indices
    weight = 2.5 * probs[ids] / (probs[ids].sum() + 1e-20)
    emit(x, router, bias, logits, ids, weight)

    def weight_matrix(rows, cols, bits, scale):
        qmax = 1 << (bits - 1)
        q = torch.randint(-qmax, qmax, (rows, cols)).float()
        q[:, 0] = -qmax  # Guarantees the native packer recovers the scale.
        return q * scale

    expected = [torch.zeros(width), torch.zeros(width)]
    for slot in range(top + 1):
        bits = 4 if slot < top else 8
        scale = 2.0 ** (-(bits - 1))
        w_gate = weight_matrix(inter, width, bits, scale)
        w_up = weight_matrix(inter, width, bits, scale)
        w_down = weight_matrix(width, inter, bits, scale / 2)
        emit(w_gate, w_up, w_down)
        limit = 4.0 if slot < top else 5.0  # Layer 38.
        g = F.silu(w_gate @ x)
        u = w_up @ x
        for i, act in enumerate((g.clamp(max=limit) * u.clamp(-limit, limit), (g * u).clamp(-limit, limit))):
            expected[i] += (w_down @ act.bfloat16().float()) * (weight[slot] if slot < top else 1.0)
    if torch.allclose(expected[0], expected[1]):
        raise AssertionError("fixture does not distinguish the two SwiGLU modes")
    emit(*expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(1224)
    torch.set_num_threads(4)
    with args.output.open("wb") as output:
        output.write(struct.pack("<8s", b"LINGREF1"))

        def emit(*tensors):
            for tensor in tensors:
                flat = array.array("f", tensor.float().contiguous().view(-1).tolist())
                if sys.byteorder != "little":
                    flat.byteswap()
                flat.tofile(output)

        kda(emit)
        mla(emit)
        moe(emit)
    print(f"PyTorch {torch.__version__}: {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
