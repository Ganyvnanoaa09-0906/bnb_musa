# -*- coding: utf-8 -*-
"""AdamW4bit — 4-bit blockwise AdamW (MUSA port of bitsandbytes-CPU ``optim/adamw4bit.py``).

Synced to the bnb-cpu dev17 semantics (2026-12-25, commits 0bed1816 / 493ea459 /
0e753d4c / a5fa2f90):

  * configurable ``blocksize`` in (64, 128, 256, 512, 1024) — default 256
  * params may be float32 / bfloat16 / float16 / float64 (grad dtype must match);
    arithmetic is done in fp32 and the result is stored back in the param dtype
  * first moment m uses the 16-level symmetric map (code * 2/15 - 1);
    second moment v >= 0 uses the 16-level *unsigned* map (code * 1/15) — full resolution
    on [0, 1] instead of 8 positive levels
  * state: state1/state2 = ceil(n/2) uint8 nibbles (high nibble = even index),
    absmax1/absmax2 = ceil(n/blocksize) fp32 -> ~1.03 B/param for blocksize 256

MUSA notes
----------
No CPU native library exists on MUSA, so the pure-torch path (kernels4bit.py) always runs.
All state / temporary tensors are allocated on the parameter's device and the code tables
are cached per device, so it works on ``musa`` as well as ``cpu``.

Native dispatch: the MUSA kernel updated in v0.4.0 (``csrc_musa/bnb_musa_kernels.mu``,
ABI ``bnb_musa-native-0.4.0``) uses the unsigned v map as well, so on MUSA / fp32 /
blocksize 256 / n % 256 == 0 the step runs in the native kernel; every other case (and a
stale v0.3.0 .so, whose ABI is rejected) falls back to the pure-torch path above.
"""
from __future__ import annotations

import os

import torch

from .kernels4bit import (
    BLOCKSIZE,
    BLOCK_SIZES,
    make_qmap_signed,
    make_qmap_unsigned,
    optimizer_update_4bit_blockwise_torch,
)

__all__ = ["AdamW4bit", "native_available", "BLOCKSIZE", "BLOCK_SIZES"]

OPT_ADAM = 0

_NATIVE = None
_NATIVE_TRIED = False
# bnb_musa: MUSA has no CPU native library — always use the pure-torch fallback.
_FORCED_OFF = True


def _native():
    """API compat: returns None on MUSA (no CPU native library), like before."""
    global _NATIVE, _NATIVE_TRIED
    if _FORCED_OFF:
        return None
    if _NATIVE_TRIED:
        return _NATIVE
    _NATIVE_TRIED = True
    if os.environ.get("BNB_ADAMW4BIT_FORCE_TORCH", "").strip() in ("1", "true", "yes"):
        return None
    return None


def native_available() -> bool:
    return _native() is not None


def _set_force_torch(flag: bool) -> None:
    """Testing hook kept for API compatibility (the MUSA port is always pure torch)."""
    global _FORCED_OFF, _NATIVE_TRIED, _NATIVE
    _FORCED_OFF = bool(flag)
    _NATIVE_TRIED = False
    _NATIVE = None


def _qmap() -> torch.Tensor:
    return make_qmap_signed()


_QMAP = _qmap()
# v >= 0: 16-level unsigned map, code c -> c * float32(1/15) (matching bnb-cpu dev17)
_QMAP2 = make_qmap_unsigned()

# bnb_musa: per-device copies of the 256-entry code tables (MUSA tensors need MUSA tables).
_QMAP_DEV = {}
_QMAP2_DEV = {}


def _qmap_dev(device):
    key = str(device)
    q = _QMAP_DEV.get(key)
    if q is None:
        q = _QMAP.to(device)
        _QMAP_DEV[key] = q
    return q


def _qmap2_dev(device):
    key = str(device)
    q = _QMAP2_DEV.get(key)
    if q is None:
        q = _QMAP2.to(device)
        _QMAP2_DEV[key] = q
    return q


def _unpack4(state: torch.Tensor, n: int) -> torch.Tensor:
    """uint8 packed nibbles -> int codes (length n)."""
    b = state[: (n + 1) // 2]
    codes = torch.empty(n, dtype=torch.uint8, device=state.device)
    codes[0::2] = b[: (n + 1) // 2] >> 4
    codes[1::2] = b[: n // 2] & 0x0F
    return codes.to(torch.long)   # uint8 indices are treated as deprecated bool masks


def _pack4(codes: torch.Tensor) -> torch.Tensor:
    """int codes (length n) -> uint8 packed nibbles (ceil(n/2)); high nibble = even."""
    n = codes.numel()
    even = codes[0::2].to(torch.uint8)
    odd = codes[1::2].to(torch.uint8)
    out = torch.empty((n + 1) // 2, dtype=torch.uint8, device=codes.device)
    out[: even.numel()] = (even << 4) | odd
    return out


def _fallback_step(opt: "AdamW4bit", group: dict, p: torch.Tensor) -> None:
    """Pure-torch AdamW4bit step — delegates to the generic 4-bit kernel.

    Same arithmetic / packing as bnb-cpu dev17 and its C kernel (unsigned v map).
    """
    BS = opt.blocksize
    n = p.numel()
    blocks = (n + BS - 1) // BS
    st = opt.state[p]
    if "state1" not in st:
        st["state1"] = torch.zeros((n + 1) // 2, dtype=torch.uint8, device=p.device)
        st["state2"] = torch.zeros((n + 1) // 2, dtype=torch.uint8, device=p.device)
        st["absmax1"] = torch.zeros(blocks, dtype=torch.float32, device=p.device)
        st["absmax2"] = torch.zeros(blocks, dtype=torch.float32, device=p.device)
        st["step"] = 0
    st["step"] += 1
    beta1, beta2 = group["betas"]
    optimizer_update_4bit_blockwise_torch(
        "adam", p.grad, p, st["state1"], st["state2"],
        float(beta1), float(beta2), 0.0, 0.0, float(group["eps"]), int(st["step"]),
        float(group["lr"]), _qmap_dev(p.device), _qmap2_dev(p.device),
        st["absmax1"], st["absmax2"], float(group["weight_decay"]), 1.0, False,
        blocksize=BS,
    )


def _musa_try(opt, group, p):
    """v0.4.0: native MUSA AdamW4bit step (needs ABI 0.4.0, fp32, blocksize 256, n % 256 == 0)."""
    from .. import native as _mn

    if not _mn.optimizer_available() or not getattr(p, "is_musa", False) or p.dtype != torch.float32:
        return False
    if opt.blocksize != BLOCKSIZE:
        return False
    n = p.numel()
    if n == 0 or (n & 255) != 0:
        return False
    g = p.grad
    if g is None or g.dtype != torch.float32 or not g.is_contiguous() or not p.is_contiguous():
        return False
    st = opt.state[p]
    if "state1" not in st:
        st["state1"] = torch.zeros(n >> 1, dtype=torch.uint8, device=p.device)
        st["state2"] = torch.zeros(n >> 1, dtype=torch.uint8, device=p.device)
        st["absmax1"] = torch.zeros(n >> 8, dtype=torch.float32, device=p.device)
        st["absmax2"] = torch.zeros(n >> 8, dtype=torch.float32, device=p.device)
        st["step"] = 0
    b1, b2 = group["betas"]
    ok = _mn.optimizer_update_4bit_blockwise_native(
        OPT_ADAM, g, p, st["state1"], st["state2"], st["absmax1"], st["absmax2"], n,
        float(b1), float(b2), 0.0, 0.0, float(group["eps"]), int(st["step"]) + 1,
        float(group["lr"]), float(group["weight_decay"]))
    if ok:
        st["step"] += 1
    return bool(ok)


class AdamW4bit(torch.optim.Optimizer):
    """4-bit blockwise AdamW; drop-in for ``torch.optim.AdamW`` on fp32/bf16/fp16/fp64 params.

    >>> opt = AdamW4bit(model.parameters(), lr=1e-4, weight_decay=0.01, blocksize=256)
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, blocksize=BLOCKSIZE):
        if blocksize not in BLOCK_SIZES:
            raise ValueError("blocksize must be one of %s, got %r" % (BLOCK_SIZES, blocksize))
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                      weight_decay=weight_decay))
        self.blocksize = blocksize
        self._qmap = _QMAP.clone()
        self._qmap2 = _QMAP2.clone()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if p.dtype not in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
                    raise TypeError("AdamW4bit supports fp32/bf16/fp16/fp64 params; got %s" % p.dtype)
                if g.dtype != p.dtype:
                    raise TypeError("AdamW4bit: grad dtype %s != param dtype %s" % (g.dtype, p.dtype))
                if not p.is_contiguous():
                    p.data = p.data.contiguous()
                if not g.is_contiguous():
                    p.grad = g.contiguous()
                if _musa_try(self, group, p):
                    continue
                _fallback_step(self, group, p)
        return loss

    def state_bytes(self) -> int:
        """Actual optimizer-state bytes held (the metric this optimizer exists for)."""
        tot = 0
        for st in self.state.values():
            for k in ("state1", "state2", "absmax1", "absmax2"):
                if k in st:
                    tot += st[k].numel() * st[k].element_size()
        return tot
