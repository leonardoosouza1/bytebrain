"""Fused CfC mix for liquid13's CfCCell, adapted from saci-trader backend/src/kernels/fused_cfc.py (Triton, ROCm).

liquid13 CfCCell (Hasani 2022 eq. 10, dt = 1):
    gate = sigmoid(-f),  out = gate * tanh(g) + (1 - gate) * tanh(h)
The three pre-activations come out of ONE stacked GEMM as fgh [..., 3H] (f | g | h). The torch path launches ~7
elementwise kernels forward and ~12 backward per decoder step; the Triton path launches 1 forward + 1 backward and
reads fgh once (saci's design: all in registers, one load per operand, one store).

Backward (by hand, checked against autograd in `fastgpu.py kerneltest`):
    d_g = dout * gate * (1 - tanh(g)^2)
    d_h = dout * (1 - gate) * (1 - tanh(h)^2)
    d_f = -dout * (tanh(g) - tanh(h)) * gate * (1 - gate)
tanh is computed as 2 / (1 + exp(-2x)) - 1 and sigmoid(-f) as 1 / (1 + exp(f)) (saturate correctly at +-inf);
they differ from torch's tanh/sigmoid by a few ulp, so the triton path is NOT bit-identical to the torch path.
CPU test: TRITON_INTERPRET=1 runs the same kernels in the triton interpreter on CPU tensors.
"""

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                          # noqa: BLE001  (no triton: torch path only)
    HAVE_TRITON = False

BLOCK = 1024


def cfc_mix_torch(fgh, H):
    """the exact op sequence of liquid13.CfCCell.forward after the three linears (dt = 1.0)."""
    f, g, h = fgh[..., :H], fgh[..., H:2 * H], fgh[..., 2 * H:]
    gate = torch.sigmoid(-f * 1.0)
    return gate * torch.tanh(g) + (1 - gate) * torch.tanh(h)


if HAVE_TRITON:
    @triton.jit
    def _cfc_fwd(fgh_ptr, out_ptr, n, H, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        row = offs // H
        col = offs - row * H
        base = row * (3 * H) + col
        f = tl.load(fgh_ptr + base, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(fgh_ptr + base + H, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(fgh_ptr + base + 2 * H, mask=mask, other=0.0).to(tl.float32)
        gate = 1.0 / (1.0 + tl.exp(f))
        tg = 2.0 / (1.0 + tl.exp(-2.0 * g)) - 1.0
        th = 2.0 / (1.0 + tl.exp(-2.0 * h)) - 1.0
        out = gate * tg + (1.0 - gate) * th
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _cfc_bwd(fgh_ptr, dout_ptr, dfgh_ptr, n, H, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        row = offs // H
        col = offs - row * H
        base = row * (3 * H) + col
        f = tl.load(fgh_ptr + base, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(fgh_ptr + base + H, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(fgh_ptr + base + 2 * H, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gate = 1.0 / (1.0 + tl.exp(f))
        tg = 2.0 / (1.0 + tl.exp(-2.0 * g)) - 1.0
        th = 2.0 / (1.0 + tl.exp(-2.0 * h)) - 1.0
        df = -do * (tg - th) * gate * (1.0 - gate)
        dg = do * gate * (1.0 - tg * tg)
        dh = do * (1.0 - gate) * (1.0 - th * th)
        tl.store(dfgh_ptr + base, df, mask=mask)
        tl.store(dfgh_ptr + base + H, dg, mask=mask)
        tl.store(dfgh_ptr + base + 2 * H, dh, mask=mask)


class _CfCMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fgh, H):
        fgh = fgh.contiguous()
        out = torch.empty(fgh.shape[:-1] + (H,), device=fgh.device, dtype=fgh.dtype)
        n = out.numel()
        _cfc_fwd[(triton.cdiv(n, BLOCK),)](fgh, out, n, H, BLOCK_SIZE=BLOCK)
        ctx.save_for_backward(fgh)
        ctx.H = H
        return out

    @staticmethod
    def backward(ctx, dout):
        (fgh,) = ctx.saved_tensors
        dout = dout.contiguous()
        dfgh = torch.empty_like(fgh)
        n = dout.numel()
        _cfc_bwd[(triton.cdiv(n, BLOCK),)](fgh, dout, dfgh, n, ctx.H, BLOCK_SIZE=BLOCK)
        return dfgh, None


def cfc_mix(fgh, H, kernel="torch"):
    if kernel == "triton":
        if not HAVE_TRITON:
            raise RuntimeError("triton not importable")
        return _CfCMix.apply(fgh, H)
    return cfc_mix_torch(fgh, H)
