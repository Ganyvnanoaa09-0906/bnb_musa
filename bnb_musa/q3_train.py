# -*- coding: utf-8 -*-
"""q3 full-parameter LSQ training layers (device-independent port of bnb-cpu dev17
``scripts/lib/quant_lora.py`` q3 path: ``QuantLinearTrainable`` + ``_Q3TrainLinearFn``).

The base weight is stored as blockwise 3-bit codes (``bnb_musa.q3bit`` layout:
``w = code * (absmax/3.5) - absmax``, code in [0, 7]); the codes stay frozen and only the
per-block ``scale`` (LSQ) is trainable.  The fused autograd function saves only
``x / wq / scale`` and rebuilds the weight in forward and backward, so multi-B models do
not materialise the fp32 weights (dev17: Qwen3-8B q3 full-param peak 9.4 GB, ~46 s/step).

On MUSA ``q3bit.native_available()`` picks the native fused ``gemm_3bit`` (forward) and
``dequantize_3bit`` (backward) automatically; on CPU it falls back to pure torch.
Registered through :func:`replace_linears_q3_lsq`.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import q3bit

__all__ = [
    "QuantLinearTrainable",
    "replace_linears_q3_lsq",
    "training_state_bytes",
]


class _Q3DequantFn(torch.autograd.Function):
    """q3 dequantisation with an analytic scale gradient (legacy / non-fused path).

    Saving codes/scale repeated to full block size costs ~20 GB for a 1.3B model;
    this saves only packed ``wq`` and ``scale`` and recomputes the code formula in
    backward: dL/dscale_b = sum_{i in b} grad_i * (code_i/3.5 - 1)."""

    @staticmethod
    def forward(ctx, wq, scale, block, out_f, in_f):
        n = out_f * in_f
        codes = q3bit.unpack_3bit(wq, block).reshape(-1)[:n].float()
        am = scale.reshape(-1).repeat_interleave(block)[:n]
        ctx.save_for_backward(wq, scale)
        ctx.block = block
        ctx.out_f = out_f
        ctx.in_f = in_f
        ctx.n = n
        return (codes * (am / 3.5) - am).reshape(out_f, in_f)

    @staticmethod
    def backward(ctx, grad_w):
        wq, scale = ctx.saved_tensors
        n, b = ctx.n, ctx.block
        nb = int(scale.numel())
        codes = q3bit.unpack_3bit(wq, b).reshape(-1)[:n].float()
        g = grad_w.reshape(-1)
        m = nb * b
        if m > n:
            pad = m - n
            codes = torch.cat([codes, codes.new_zeros(pad)])
            g = torch.cat([g, g.new_zeros(pad)])
        coeff = codes.view(nb, b) / 3.5 - 1.0
        gs = (g.view(nb, b) * coeff).sum(dim=1)
        return None, gs.reshape(scale.shape).to(scale.dtype), None, None, None


class _Q3TrainLinearFn(torch.autograd.Function):
    """q3 (LSQ, ste_mode=None) linear: dequantise in fwd and bwd, analytic scale grad.

    F.linear(x, dequant(wq, scale), bias) makes autograd retain the fp32 dequantised
    weight of every layer for dX (4 B/param per layer; Qwen3-8B ~28 GB -> OOM).
    This saves only x / wq / scale and rebuilds the weight in backward.
    """

    @staticmethod
    def forward(ctx, x, wq, scale, bias, block, out_f, in_f):
        lead = x.shape[:-1]
        x2 = x.reshape(-1, in_f).float()
        # dev17 heuristic: fused gemm for K<=4096 (CPU: native gemm slower for K=12288);
        # override with BNB_Q3_GEMM_MAX_K (e.g. a large value to always use fused GEMM).
        max_k = int(os.environ.get("BNB_Q3_GEMM_MAX_K", "4096"))
        if in_f <= max_k and q3bit.native_available():
            # fused dequant+GEMM, no fp32 weight materialisation
            y = q3bit.gemm_3bit(x2.contiguous(), wq, scale.reshape(-1), block=block)
            y = y.reshape(*lead, out_f)
        else:
            w = q3bit.dequantize_3bit(wq, scale.reshape(-1), (out_f, in_f), block=block)
            y = x @ w.t()
        if bias is not None:
            y = y + bias.float()
        y = y.to(x.dtype)
        ctx.save_for_backward(x, wq, scale)
        ctx.block = block
        ctx.out_f = out_f
        ctx.in_f = in_f
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return y

    @staticmethod
    def backward(ctx, dy):
        x, wq, scale = ctx.saved_tensors
        n = ctx.out_f * ctx.in_f
        b = ctx.block
        nb = int(scale.numel())
        w = q3bit.dequantize_3bit(wq, scale.reshape(-1),
                                  (ctx.out_f, ctx.in_f), block=b).float()
        dy2 = dy.reshape(-1, ctx.out_f).float()
        x2 = x.reshape(-1, ctx.in_f).float()
        gx = (dy2 @ w).to(x.dtype).reshape(x.shape)
        gw = dy2.t() @ x2
        # w = am*(code/3.5 - 1)  =>  dw/dam = w/am, so  dL/dam_b = sum_{i in b} gw_i*w_i / am_b
        wv = w.reshape(-1).float()
        gwv = gw.reshape(-1)
        m = nb * b
        if m > n:
            wv = torch.cat([wv, wv.new_zeros(m - n)])
            gwv = torch.cat([gwv, gwv.new_zeros(m - n)])
        prod = (gwv.view(nb, b) * wv.view(nb, b)).sum(dim=1)
        # signed division (scale may be negative after an AdamW step -- w = am*(code/3.5-1)
        # is linear in am, so dw/dam = w/am holds for any sign); am == 0 -> 0
        am = scale.reshape(-1).float()
        nz = am != 0
        gsf = torch.where(nz, prod / torch.where(nz, am, torch.ones_like(am)),
                          torch.zeros_like(prod))
        if bool((~nz).any()):
            # am == 0: w/am gives nothing; fall back to the code formula for those blocks
            codes = q3bit.unpack_3bit(wq, b).reshape(-1)[:n].float()
            if m > n:
                codes = torch.cat([codes, codes.new_zeros(m - n)])
            coeff = codes.view(nb, b) / 3.5 - 1.0
            gs_zero = (gwv.view(nb, b) * coeff).sum(dim=1)
            gsf = torch.where(nz, gsf, gs_zero)
        gs = gsf.reshape(scale.shape).to(scale.dtype)
        gb = dy2.sum(dim=0).to(ctx.bias_dtype) if ctx.has_bias else None
        return gx, None, gs, gb, None, None, None


class _Q3SteFn(torch.autograd.Function):
    """latent shadow -> q3 codes -> dequant; STE backward (saves only latent + scale).

    forward: q = round(clamp(latent/(scale/3.5)+3.5, 0, 7)); dq = q*(scale/3.5) - scale.
    backward: dL/dlatent = dL/dw (identity); dL/dscale_b = sum_{i in b} grad_i*(q_i/3.5 - 1)."""

    @staticmethod
    def forward(ctx, latent, scale, block, out_f, in_f):
        n = out_f * in_f
        nb = int(scale.numel())
        lat = latent.detach().float().reshape(-1)
        pad = nb * block - n
        if pad:
            lat = torch.cat([lat, lat.new_zeros(pad)])
        am = scale.reshape(-1).float()
        step = (am / 3.5).clamp_min(1e-12)
        q = torch.round(lat.view(nb, block) / step.unsqueeze(1) + 3.5).clamp(0, 7)
        dq = (q * step.unsqueeze(1) - am.unsqueeze(1)).reshape(-1)[:n].reshape(out_f, in_f)
        ctx.save_for_backward(latent, scale)
        ctx.block = block
        ctx.n = n
        ctx.nb = nb
        return dq

    @staticmethod
    def backward(ctx, grad_w):
        latent, scale = ctx.saved_tensors
        n, b, nb = ctx.n, ctx.block, ctx.nb
        lat = latent.detach().float().reshape(-1)
        pad = nb * b - n
        if pad:
            lat = torch.cat([lat, lat.new_zeros(pad)])
        am = scale.reshape(-1).float()
        step = (am / 3.5).clamp_min(1e-12)
        q = torch.round(lat.view(nb, b) / step.unsqueeze(1) + 3.5).clamp(0, 7)
        g = grad_w.reshape(-1).float()
        if pad:
            g = torch.cat([g, g.new_zeros(pad)])
        gs = (g.view(nb, b) * (q / 3.5 - 1.0)).sum(dim=1)
        return grad_w.to(latent.dtype), gs.reshape(scale.shape).to(scale.dtype), None, None, None


class QuantLinearTrainable(nn.Module):
    """q3 quantised base with trainable per-block LSQ scale (no fp32 master weights).

    ``quant_dtype`` accepts ``"q3"`` / ``"q3bit"`` only (other quant_schemes are outside
    this port).  ``ste_mode=None`` trains only the scale (the validated default);
    ``"latent"`` / ``"latent_fp16"`` / ``"codes"`` / ``"codes_ef"`` are the experimental
    code-learning modes from dev17.
    """

    def __init__(self, weight: torch.Tensor, bias, quant_dtype: str = "q3",
                 blocksize: int | None = None, ste_mode: str | None = None):
        super().__init__()
        if quant_dtype not in ("q3", "q3bit"):
            raise NotImplementedError(
                "bnb_musa.q3_train.QuantLinearTrainable only supports quant_dtype='q3' "
                "(got %r); 8bit/nf4/fp4 quant_base stay in the bnb-cpu fork for now" % (quant_dtype,))
        self.out_features, self.in_features = weight.shape
        self.quant_dtype = "q3"
        self.ste_mode = None if ste_mode in (None, "", "none") else ste_mode
        self._gw = None
        w = weight.detach().float()
        self.blocksize = blocksize or 64
        wq, absmax = q3bit.quantize_3bit(w, block=self.blocksize)
        if self.ste_mode is None:
            self.register_buffer("wq", wq)                              # 3-bit packed codes (frozen)
            self.register_buffer("code", None)                          # 3-bit has no codebook
            self.scale = nn.Parameter(absmax.detach().float().clone())  # per-block absmax (LSQ)
        elif self.ste_mode in ("latent", "latent_fp16", "codes", "codes_ef"):
            n = self.out_features * self.in_features
            nb = (n + self.blocksize - 1) // self.blocksize
            self.register_buffer("wq", wq.reshape(-1).reshape(nb, -1).contiguous())
            self.register_buffer("code", None)
            self.scale = nn.Parameter(absmax.detach().float().reshape(-1).clone())
            if self.ste_mode == "latent":
                self.latent = nn.Parameter(w.clone())                   # fp32 shadow (STE)
            elif self.ste_mode == "latent_fp16":
                self.latent = nn.Parameter(w.to(torch.float16).clone())  # fp16 shadow (STE)
            elif self.ste_mode == "codes_ef":
                self.register_buffer("res", torch.zeros(nb * self.blocksize,
                                                        dtype=torch.float16))  # code-unit residual
        else:
            raise ValueError(f"unsupported ste_mode: {self.ste_mode!r}")
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float().clone())
        else:
            self.register_buffer("bias", None)

    def _dequant(self) -> torch.Tensor:
        # code in [0,7], center 3.5: w = code*(absmax/3.5) - absmax; custom Function keeps
        # only wq+scale for backward (don't call q3bit.dequantize_3bit here: native ctypes
        # breaks autograd).
        return _Q3DequantFn.apply(self.wq, self.scale, self.blocksize,
                                  self.out_features, self.in_features)

    def _dequant_ste(self) -> torch.Tensor:
        return _Q3SteFn.apply(self.latent, self.scale, self.blocksize,
                              self.out_features, self.in_features)

    def _gw_hook(self, g: torch.Tensor) -> None:
        self._gw = g.detach()

    @torch.no_grad()
    def step_codes(self, lr: float) -> int:
        """Low-memory code update (no shadow weights) from the last captured dL/dw."""
        if self.ste_mode not in ("codes", "codes_ef") or self._gw is None:
            return 0
        n = self.out_features * self.in_features
        nb = self.scale.numel()
        block = self.blocksize
        m = nb * block
        g = self._gw.reshape(-1)[:n].float()
        if m > n:
            g = torch.cat([g, g.new_zeros(m - n)])
        am = self.scale.detach().reshape(-1).float()
        step = (am / 3.5).clamp_min(1e-12).repeat_interleave(block)
        u = -(float(lr) * g) / step
        codes = q3bit.unpack_3bit(self.wq, block).reshape(-1).long()
        if self.ste_mode == "codes":
            u = u.clamp(-1.0, 1.0)
            fl = torch.floor(u)
            dc = fl + (torch.rand_like(u) < (u - fl)).float()
        else:
            tot = u + self.res.float()
            dc = torch.round(tot).clamp(-1.0, 1.0)
            self.res.copy_((tot - dc).to(self.res.dtype))
        new = (codes + dc.long()).clamp_(0, 7).to(torch.uint8)
        nchg = int((new != codes.to(torch.uint8)).sum().item())
        self.wq = q3bit.pack_3bit(new.reshape(nb, block))
        self._gw = None
        return nchg

    @torch.no_grad()
    def refresh_codes(self) -> int:
        """latent modes: write the codes of the current shadow weight into packed wq."""
        if self.ste_mode not in ("latent", "latent_fp16"):
            return 0
        n = self.out_features * self.in_features
        nb = self.scale.numel()
        block = self.blocksize
        lat = self.latent.detach().float().reshape(-1)
        pad = nb * block - n
        if pad:
            lat = torch.cat([lat, lat.new_zeros(pad)])
        step = (self.scale.detach().float().reshape(-1) / 3.5).clamp_min(1e-12)
        q = torch.round(lat.view(nb, block) / step.unsqueeze(1) + 3.5).clamp(0, 7).to(torch.uint8)
        self.wq = q3bit.pack_3bit(q)
        return int(q.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ste_mode in ("latent", "latent_fp16"):
            b = self.bias.to(x.dtype) if self.bias is not None else None
            return F.linear(x, self._dequant_ste().to(x.dtype), b)
        if self.ste_mode in ("codes", "codes_ef"):
            w = self._dequant()
            self._gw = None
            if torch.is_grad_enabled() and w.requires_grad:
                w.register_hook(self._gw_hook)
            b = self.bias.to(x.dtype) if self.bias is not None else None
            return F.linear(x, w.to(x.dtype), b)
        return _Q3TrainLinearFn.apply(x, self.wq, self.scale, self.bias,
                                      self.blocksize, self.out_features,
                                      self.in_features)

    def quant_weight_bytes(self) -> int:
        """Bytes actually stored for the quantised base (codes + scale; q3 has no codebook)."""
        return (self.wq.numel() * self.wq.element_size()
                + self.scale.numel() * self.scale.element_size())

    def training_state_bytes(self) -> int:
        """Extra bytes kept for code learning (shadow weight and/or residual)."""
        extra = 0
        if self.ste_mode in ("latent", "latent_fp16"):
            extra += self.latent.numel() * self.latent.element_size()
        if self.ste_mode == "codes_ef":
            extra += self.res.numel() * self.res.element_size()
        return extra

    def extra_repr(self) -> str:
        s = (f"out={self.out_features}, in={self.in_features}, "
             f"quant={self.quant_dtype}, bs={self.blocksize}, LSQ")
        if self.ste_mode is not None:
            s += f", ste={self.ste_mode}"
        return s


def training_state_bytes(model: nn.Module) -> int:
    """Sum of stored quantised base bytes (+ extra code-learning state) over the model."""
    total = 0
    for m in model.modules():
        if isinstance(m, QuantLinearTrainable):
            total += m.quant_weight_bytes() + m.training_state_bytes()
        elif isinstance(m, q3bit.QuantLinear3bit):
            total += m.packed.numel() + m.absmax.numel() * 4
    return total


def replace_linears_q3_lsq(model: nn.Module, block: int = 64,
                           skip_names=("lm_head", "embed_tokens"),
                           ste_mode: str | None = None, name_prefix: str = "") -> int:
    """Replace every ``nn.Linear`` child with :class:`QuantLinearTrainable` (q3, LSQ).

    Layers whose leaf name is in ``skip_names`` stay in full precision (``lm_head`` by
    default).  Returns the number of replaced layers.
    """
    n = 0
    for name, child in list(model.named_children()):
        full = f"{name_prefix}.{name}" if name_prefix else name
        if isinstance(child, nn.Linear) and not isinstance(child, QuantLinearTrainable):
            if name in skip_names:
                continue
            q = QuantLinearTrainable(child.weight, child.bias, quant_dtype="q3",
                                     blocksize=block, ste_mode=ste_mode)
            setattr(model, name, q)
            n += 1
        else:
            n += replace_linears_q3_lsq(child, block=block, skip_names=skip_names,
                                        ste_mode=ste_mode, name_prefix=full)
    return n
