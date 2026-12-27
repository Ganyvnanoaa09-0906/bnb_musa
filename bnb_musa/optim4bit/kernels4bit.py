# -*- coding: utf-8 -*-
"""kernels4bit.py — pure-torch 4-bit blockwise optimizer step (port of bnb-cpu dev17).

This mirrors the scalar semantics of the bitsandbytes-CPU fork's C kernel
``coptimizer_update_4bit_blockwise_cpu`` (dev17, commit 0e753d4c):

  * optimizer ids: 0 = adam/adamw/lamb, 1 = momentum/lars/sgd(momentum),
    2 = lion, 3 = rmsprop, 4 = adagrad, 5 = ademamix
  * state1/state2: ceil(n / 2) uint8, two 4-bit codes per byte, HIGH nibble = even index
  * absmax1/absmax2: ceil(n / blocksize) fp32, one absmax per block
  * first moment (m) uses the 16-level symmetric map   code -> code * 2/15 - 1
  * second moment (v >= 0) uses the 16-level *unsigned* map  code -> code / 15
    (dev17 improvement: full resolution on [0, 1] instead of 8 positive levels)
  * non-finite gradients in the two-state families leave p unchanged and zero the states
  * ``skip_zeros`` (one-state families only) leaves state/p untouched where g == 0
  * param dtypes fp32 / bf16 / fp16 / fp64 are all computed in fp32 (like the C kernel)

Every temporary lives on the parameter's device, so the same code runs on CPU (used by
the parity self-tests) and on MUSA.  ``blocksize`` defaults to 256 (the unified
bitsandbytes classes); the dedicated ``AdamW4bit`` passes its configurable block size.
"""
from __future__ import annotations

import math
import struct

import torch

__all__ = [
    "BLOCKSIZE",
    "BLOCK_SIZES",
    "OPT_IDS",
    "optimizer_update_4bit_blockwise_torch",
    "make_qmap_signed",
    "make_qmap_unsigned",
]

BLOCKSIZE = 256
BLOCK_SIZES = (64, 128, 256, 512, 1024)
_OPT_BLOCK = 256          # the unified bnb.optim classes always use 256

OPT_ADAM = 0
OPT_MOMENTUM = 1
OPT_LION = 2
OPT_RMSPROP = 3
OPT_ADAGRAD = 4
OPT_ADEMAMIX = 5

OPT_IDS = {
    "adam": OPT_ADAM,
    "adamw": OPT_ADAM,
    "lamb": OPT_ADAM,
    "momentum": OPT_MOMENTUM,
    "lars": OPT_MOMENTUM,
    "lion": OPT_LION,
    "rmsprop": OPT_RMSPROP,
    "adagrad": OPT_ADAGRAD,
    "ademamix": OPT_ADEMAMIX,
}


# --------------------------------------------------------------------------- #
# code tables
# --------------------------------------------------------------------------- #
def make_qmap_signed(device=None) -> torch.Tensor:
    """256-entry table; only the first 16 codes are used: c * 2/15 - 1 (code 8 ~ 0)."""
    q = torch.arange(256, dtype=torch.float32, device=device) % 16
    return q * (2.0 / 15.0) - 1.0


def make_qmap_unsigned(device=None) -> torch.Tensor:
    """256-entry table; first 16 codes: c * (1/15).  Used for the second moment v >= 0."""
    q = torch.arange(256, dtype=torch.float32, device=device) % 16
    return q * torch.tensor(1.0 / 15.0, dtype=torch.float32, device=device)


# --------------------------------------------------------------------------- #
# packing helpers (same layout as AdamW4bit / the C kernels)
# --------------------------------------------------------------------------- #
def _unpack4(state: torch.Tensor, n: int) -> torch.Tensor:
    """uint8 packed nibbles -> int64 codes of length n (high nibble = even index)."""
    b = state[: (n + 1) // 2]
    codes = torch.empty(n, dtype=torch.uint8, device=state.device)
    codes[0::2] = b[: (n + 1) // 2] >> 4
    codes[1::2] = b[: n // 2] & 0x0F
    return codes.to(torch.long)


def _pack4(codes: torch.Tensor) -> torch.Tensor:
    """codes (length n) -> uint8 packed nibbles (ceil(n/2) bytes); high nibble = even."""
    n = codes.numel()
    even = codes[0::2].to(torch.uint8)
    odd = codes[1::2].to(torch.uint8)
    if odd.numel() < even.numel():
        # odd n: the last byte's low nibble is left as 0 (same as the C kernel's opt4_set)
        odd = torch.cat([odd, odd.new_zeros(1)])
    out = torch.empty((n + 1) // 2, dtype=torch.uint8, device=codes.device)
    out[:] = (even << 4) | odd
    return out


def _f32(x) -> float:
    """Round a Python float to float32 and return it as a double holding that value.

    The C kernels do all scalar arithmetic in ``float`` (e.g. ``om1 = 1.0f - beta1``,
    ``step_size = -lr * c2 / c1``).  Rounding the constants the same way makes the torch
    path follow the same rounding sequence (avoids systematic 1-ulp differences).
    """
    return struct.unpack("f", struct.pack("f", float(x)))[0]


# --------------------------------------------------------------------------- #
# requantisation
# --------------------------------------------------------------------------- #
def _absmax_blocks(s: torch.Tensor) -> torch.Tensor:
    """per-block max |s| in fp32; NaN entries are ignored (like C's fmaxf chain)."""
    s0 = torch.where(torch.isnan(s), torch.zeros_like(s), s)
    return s0.abs().amax(dim=1).to(torch.float32)


def _quant_signed(s: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
    """codes (float, 0..15) for the symmetric map; non-finite -> 8, zero block -> 8."""
    inv = torch.where(am > 0, 1.0 / am, torch.zeros_like(am))
    x = s * inv[:, None]
    c = torch.round((x + 1.0) * 7.5).clamp(0.0, 15.0)
    c = torch.where(torch.isfinite(x), c, torch.full_like(c, 8.0))
    return torch.where((am <= 0)[:, None], torch.full_like(c, 8.0), c)


def _quant_unsigned(s: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
    """codes (float, 1..15 for non-zero blocks) for the unsigned map; zero block -> 0.

    Mirrors opt4_quant_u: rint(x * 15) clamped to [1, 15]; a zero absmax block stores 0.
    """
    inv = torch.where(am > 0, 1.0 / am, torch.zeros_like(am))
    x = s * inv[:, None]
    c = torch.round(x * 15.0).clamp(1.0, 15.0)
    c = torch.where(torch.isfinite(x), c, torch.ones_like(c))
    return torch.where((am <= 0)[:, None], torch.zeros_like(c), c)


# --------------------------------------------------------------------------- #
# the update
# --------------------------------------------------------------------------- #
def optimizer_update_4bit_blockwise_torch(
    optimizer_name: str,
    g: torch.Tensor,
    p: torch.Tensor,
    state1: torch.Tensor,
    state2,
    beta1: float,
    beta2: float,
    beta3: float,
    alpha: float,
    eps: float,
    step: int,
    lr: float,
    qmap1: torch.Tensor,
    qmap2,
    absmax1: torch.Tensor,
    absmax2,
    weight_decay: float = 0.0,
    gnorm_scale: float = 1.0,
    skip_zeros: bool = False,
    blocksize: int = BLOCKSIZE,
) -> None:
    """In-place 4-bit blockwise optimizer step (pure torch, device-agnostic).

    Same argument order as ``bitsandbytes.functional.optimizer_update_8bit_blockwise``
    / the fork's ``optimizer_update_4bit_blockwise``.  ``state2`` is None for the
    one-state families (momentum/lion/rmsprop/adagrad); AdEMAMix packs the slow EMA in
    ``state1[half:2*half]`` with ``absmax1[blocks:2*blocks]`` (like the C kernel).
    """
    oid = OPT_IDS.get(str(optimizer_name).lower())
    if oid is None:
        raise ValueError("optimizer_update_4bit_blockwise: unsupported optimizer %r" % (optimizer_name,))
    bs = int(blocksize)
    if bs not in BLOCK_SIZES:
        raise ValueError("blocksize must be one of %s, got %r" % (BLOCK_SIZES, blocksize))
    n = p.numel()
    if n == 0:
        return
    one_state = state2 is None
    ademamix = oid == OPT_ADEMAMIX
    if ademamix and one_state:
        raise ValueError("optimizer_update_4bit_blockwise: ademamix needs state2")
    if oid in (OPT_MOMENTUM, OPT_LION, OPT_RMSPROP, OPT_ADAGRAD) and not one_state:
        raise ValueError("optimizer_update_4bit_blockwise: %s is a one-state family (state2 must be None)"
                         % optimizer_name)

    blocks = (n + bs - 1) // bs
    half = (n + 1) // 2
    pad = blocks * bs - n
    dev = p.device

    # float32 scalar constants, computed with the same rounding order as the C kernels
    b1 = _f32(beta1)
    b2 = _f32(beta2)
    b3 = _f32(beta3)
    om1 = _f32(1.0 - b1)
    om2 = _f32(1.0 - b2)
    om3 = _f32(1.0 - b3)
    lr_f = _f32(lr)
    wd_f = _f32(weight_decay)
    eps_f = _f32(eps)
    alpha_f = _f32(alpha)
    gn_f = _f32(gnorm_scale)
    use_wd = wd_f > 0.0
    wd_fac = _f32(1.0 - _f32(lr_f * wd_f)) if use_wd else 1.0
    corr1 = _f32(1.0 - _f32(b1 ** step))
    corr2 = _f32(math.sqrt(_f32(1.0 - _f32(b2 ** step))))

    with torch.no_grad():
        # --- flatten inputs to fp32 blocks (padded lanes are exactly zero) ---
        g_flat = g.detach().reshape(-1).to(torch.float32)
        p_flat = p.detach().reshape(-1).to(torch.float32)
        if pad:
            g_flat = torch.cat([g_flat, g_flat.new_zeros(pad)])
            p_flat = torch.cat([p_flat, p_flat.new_zeros(pad)])
        g_raw = g_flat.view(blocks, bs)
        pv = p_flat.view(blocks, bs)
        # lanes beyond n in the last block do not exist in the C kernel's block loop
        # (cnt = end - begin); mask them to zero so they cannot pollute the block absmax.
        valid = None
        if pad:
            valid = (torch.arange(blocks * bs, device=dev) < n).view(blocks, bs)

        a1 = absmax1.reshape(-1).to(torch.float32)
        am1 = a1[:blocks]
        c1_codes = _unpack4(state1[:half], n)
        if pad:
            c1_codes = torch.cat([c1_codes, c1_codes.new_zeros(pad)])
        s1 = qmap1.to(device=dev, dtype=torch.float32)[c1_codes].view(blocks, bs) * am1[:, None]

        if not one_state:
            am2 = absmax2.reshape(-1).to(torch.float32)[:blocks]
            c2_codes = _unpack4(state2[:half], n)
            if pad:
                c2_codes = torch.cat([c2_codes, c2_codes.new_zeros(pad)])
            s2 = qmap2.to(device=dev, dtype=torch.float32)[c2_codes].view(blocks, bs) * am2[:, None]

        gv = g_raw * gn_f

        if not one_state:
            # ---- two-state families: adam / adamw / lamb / ademamix ----
            finite = torch.isfinite(g_raw)
            keep = finite if valid is None else (finite & valid)
            # same operation order as the AVX2 2-state kernel:
            #   v = v * b2 + (1 - b2) * (g * g);  m = m * b1 + (1 - b1) * g
            s1n = s1 * b1 + om1 * gv
            s2n = s2 * b2 + om2 * (gv * gv)
            if ademamix:
                am3 = a1[blocks:2 * blocks]
                c3_codes = _unpack4(state1[half:2 * half], n)
                if pad:
                    c3_codes = torch.cat([c3_codes, c3_codes.new_zeros(pad)])
                s3 = qmap1.to(device=dev, dtype=torch.float32)[c3_codes].view(blocks, bs) * am3[:, None]
                s3n = s3 * b3 + om3 * gv
                s3n = torch.where(keep, s3n, torch.zeros_like(s3n))
            z = torch.zeros_like(s1n)
            s1n = torch.where(keep, s1n, z)
            s2n = torch.where(keep, s2n, z)
            if ademamix:
                # scalar kernel semantics (opt_update_p), i.e. the real AdEMAMix update.
                # (bnb-cpu dev17's AVX2 2-state kernel vectorises this with the Adam
                #  formula and ignores alpha/s3 for full 8-element chunks -- see docs.)
                pn = pv - lr_f * ((s1n / corr1 + alpha_f * s3n) / (torch.sqrt(s2n) / corr2 + eps_f))
            else:
                step_size = _f32(_f32(-lr_f * corr2) / corr1)
                veps = _f32(corr2 * eps_f)
                pn = pv + step_size * (s1n / (torch.sqrt(s2n) + veps))
            if use_wd:
                pn = pn * wd_fac
            pn = torch.where(keep, pn, pv)
        else:
            # ---- one-state families: momentum / lion / rmsprop / adagrad ----
            active = (g_raw != 0.0) if skip_zeros else torch.ones_like(g_raw, dtype=torch.bool)
            if valid is not None:
                active = active & valid
            ge = gv
            if use_wd and oid != OPT_LION:
                ge = ge + pv * wd_f
            if oid == OPT_MOMENTUM:
                s1n = ge if step == 1 else s1 * b1 + ge
                pn = pv - lr_f * s1n
            elif oid == OPT_LION:
                interp = s1 * b1 + om1 * ge
                dir_ = lr_f * torch.sign(interp)
                s1n = s1 * b2 + om2 * ge
                pl = pv * wd_fac if use_wd else pv
                pn = pl - dir_
            elif oid == OPT_RMSPROP:
                s1n = s1 * b1 + om1 * (ge * ge)
                pn = pv - lr_f * (g_raw / (torch.sqrt(s1n) + eps_f))
            elif oid == OPT_ADAGRAD:
                s1n = s1 + ge * ge
                pn = pv - lr_f * (g_raw / (torch.sqrt(s1n) + eps_f))
            else:  # pragma: no cover - guarded by OPT_IDS
                raise ValueError(optimizer_name)
            keep_state = torch.where(active, s1n, s1)
            if valid is not None:
                keep_state = torch.where(valid, keep_state, torch.zeros_like(keep_state))
            s1n = keep_state
            pn = torch.where(active, pn, pv)

        # --- requantise and write back in place (block absmax first, then codes) ---
        am1n = _absmax_blocks(s1n)
        n1_codes = _quant_signed(s1n, am1n).reshape(-1)[:n].to(torch.uint8)
        new_state1 = _pack4(n1_codes)
        absmax1.reshape(-1)[:blocks].copy_(am1n)

        if not one_state:
            am2n = _absmax_blocks(s2n)
            n2_codes = _quant_unsigned(s2n, am2n).reshape(-1)[:n].to(torch.uint8)
            new_state2 = _pack4(n2_codes)
            absmax2.reshape(-1)[:blocks].copy_(am2n)
            if ademamix:
                am3n = _absmax_blocks(s3n)
                n3_codes = _quant_signed(s3n, am3n).reshape(-1)[:n].to(torch.uint8)
                new_state1 = torch.cat([new_state1, _pack4(n3_codes)])
                absmax1.reshape(-1)[blocks:2 * blocks].copy_(am3n)

        state1[: new_state1.numel()].copy_(new_state1)
        if not one_state:
            state2[: new_state2.numel()].copy_(new_state2)

        p.copy_(pn.reshape(-1)[:n].reshape(p.shape).to(p.dtype))
