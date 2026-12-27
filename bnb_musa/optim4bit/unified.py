# -*- coding: utf-8 -*-
"""unified.py — ``optim_bits=4`` for the unified ``bnb.optim.*`` classes (runtime patch).

bnb-cpu dev17 (commit 0a1aebcc, "optim_bits=4 for the unified bnb.optim classes (all CPU
families)") taught the stock bitsandbytes optimizer classes to keep 4-bit blockwise state.
bnb_musa pins stock bitsandbytes 0.50.2, whose ``Optimizer2State`` / ``Optimizer1State`` /
``AdEMAMix`` only know optim_bits 8 and 32.  Instead of forking bitsandbytes, bnb_musa
installs a small, idempotent runtime patch:

  * ``Optimizer2State.init_state`` / ``update_step``  — two-state 4-bit layout
    (Adam, AdamW, LAMB, Paged* variants, …)
  * ``Optimizer1State.init_state`` / ``update_step``  — one-state 4-bit layout
    (SGD(momentum), LARS, Lion, RMSprop, Adagrad, Paged* variants)
  * ``AdEMAMix.init_state`` / ``update_step``         — packed slow EMA
    (state1 = [fast half | slow half], absmax1 = [fast blocks | slow blocks]) + schedules

The state layout is identical to the fork's C kernel path:

    state1/state2 : ceil(n/2) uint8 nibbles (high nibble = even index), 256-element blocks
    absmax1/2     : ceil(n/256) fp32, one absmax per block
    qmap1         : 16-level symmetric map (c * 2/15 - 1) for m / the slow EMA
    qmap2         : 16-level unsigned map (c / 15) for v >= 0

The step is performed by ``optimizer_update_4bit_blockwise_torch`` (pure torch), so it
works on any device (musa / cpu) and needs no native library.  Parameters smaller than
``min_8bit_size`` keep the 32-bit float state exactly like bnb (and like the fork).
optim_bits 8 / 32 and all non-4-bit code paths are passed through to the original methods.

The patch is skipped automatically when the installed bitsandbytes already knows
optim_bits=4 natively (e.g. bnb-cpu ≥ dev17, detected by ``F.optimizer_update_4bit_blockwise``).
Call ``install()`` / ``uninstall()`` to control it explicitly.
"""
from __future__ import annotations

import math

import torch

from .kernels4bit import (
    OPT_IDS,
    make_qmap_signed,
    make_qmap_unsigned,
    optimizer_update_4bit_blockwise_torch,
)

__all__ = ["install", "uninstall", "installed", "INSTALL_INFO"]

_INSTALLED = False
_ORIG = {}          # name -> original function
INSTALL_INFO = {"installed": False, "reason": "not attempted"}


def _make_4bit_qmap(device=None):
    """16-level symmetric linear quantisation map for the first moment (code 8 ~ 0)."""
    return make_qmap_signed(device)


def _make_4bit_qmap_u(device=None):
    """16-level unsigned linear map for the second moment v >= 0."""
    return make_qmap_unsigned(device)


def _native_4bit_try(optimizer_name, grad, p, state1, state2, absmax1, absmax2,
                     beta1, beta2, beta3, alpha, eps, step, lr, weight_decay, skip_zeros):
    """v0.4.0: run the step in the native MUSA kernel when usable; False -> pure torch."""
    if skip_zeros or not getattr(p, "is_musa", False) or p.dtype != torch.float32:
        return False
    from .. import native as _mn

    if not _mn.optimizer_available():
        return False
    n = p.numel()
    if n == 0 or (n & 255) != 0:
        return False
    if not (p.is_contiguous() and grad.is_contiguous()):
        return False
    oid = OPT_IDS.get(str(optimizer_name).lower())
    if oid is None:
        return False
    return bool(_mn.optimizer_update_4bit_blockwise_native(
        oid, grad, p, state1, state2, absmax1, absmax2, n,
        float(beta1), float(beta2), float(beta3), float(alpha), float(eps), int(step),
        float(lr), float(weight_decay)))


# --------------------------------------------------------------------------- #
# Optimizer2State (two-state families: Adam / AdamW / LAMB / …)
# --------------------------------------------------------------------------- #
def _opt2_init_state(self, group, p, gindex, pindex):
    config = self.get_config(gindex, pindex, group)
    if config["optim_bits"] != 4:
        return _ORIG["opt2_init_state"](self, group, p, gindex, pindex)

    n = p.numel()
    state = self.state[p]
    state["step"] = 0
    if n < config["min_8bit_size"]:
        # same fallback as stock bnb / the fork: small params keep fp32 state
        state["state1"] = self.get_state_buffer(p, dtype=torch.float32)
        state["state2"] = self.get_state_buffer(p, dtype=torch.float32)
    else:
        blocks = (n + 255) // 256
        half = (n + 1) // 2
        state["state1"] = torch.zeros(half, dtype=torch.uint8, device=p.device)
        state["state2"] = torch.zeros(half, dtype=torch.uint8, device=p.device)
        state["absmax1"] = torch.zeros(blocks, dtype=torch.float32, device=p.device)
        state["absmax2"] = torch.zeros(blocks, dtype=torch.float32, device=p.device)
        state["qmap1"] = _make_4bit_qmap(p.device)
        state["qmap2"] = _make_4bit_qmap_u(p.device)
    if config["max_unorm"] > 0.0:
        state["unorm_vec"] = torch.zeros((1,), device=p.device)


def _opt2_update_step(self, group, p, gindex, pindex):
    config = self.get_config(gindex, pindex, group)
    state = self.state.get(p)
    if config["optim_bits"] != 4 or state is None or state.get("state1") is None \
            or state["state1"].dtype != torch.uint8:
        # not 4-bit, or the fp32 fallback for tiny params: stock code handles both
        return _ORIG["opt2_update_step"](self, group, p, gindex, pindex)

    p.data = p.data.contiguous()
    p.grad = p.grad.contiguous()
    grad = p.grad
    state["step"] += 1
    step = state["step"]
    betas = config["betas"]
    beta1 = float(betas[0])
    beta2 = float(betas[1])
    beta3 = float(betas[2]) if len(betas) > 2 else 0.0
    alpha = float(config.get("alpha", 0.0))
    eps = float(config["eps"])
    lr = float(config["lr"])
    wd = float(config["weight_decay"])
    skip = bool(config["skip_zeros"])
    if not _native_4bit_try(self.optimizer_name, grad, p, state["state1"], state.get("state2"),
                            state["absmax1"], state.get("absmax2"),
                            beta1, beta2, beta3, alpha, eps, step, lr, wd, skip):
        optimizer_update_4bit_blockwise_torch(
            self.optimizer_name,
            grad, p,
            state["state1"], state.get("state2"),
            beta1, beta2, beta3, alpha, eps, int(step), lr,
            state["qmap1"], state.get("qmap2"),
            state["absmax1"], state.get("absmax2"),
            wd, 1.0, skip,
        )


# --------------------------------------------------------------------------- #
# Optimizer1State (one-state families: SGD(momentum) / LARS / Lion / RMSprop / Adagrad)
# --------------------------------------------------------------------------- #
def _opt1_init_state(self, group, p, gindex, pindex):
    config = self.get_config(gindex, pindex, group)
    if config["optim_bits"] != 4:
        return _ORIG["opt1_init_state"](self, group, p, gindex, pindex)

    n = p.numel()
    state = self.state[p]
    state["step"] = 0
    if n < config["min_8bit_size"]:
        state["state1"] = self.get_state_buffer(p, dtype=torch.float32)
    else:
        blocks = (n + 255) // 256
        state["state1"] = torch.zeros((n + 1) // 2, dtype=torch.uint8, device=p.device)
        state["absmax1"] = torch.zeros(blocks, dtype=torch.float32, device=p.device)
        state["qmap1"] = _make_4bit_qmap(p.device)
    if config["max_unorm"] > 0.0:
        state["unorm_vec"] = torch.zeros((1,), device=p.device)


def _opt1_update_step(self, group, p, gindex, pindex):
    config = self.get_config(gindex, pindex, group)
    state = self.state.get(p)
    if config["optim_bits"] != 4 or state is None or state.get("state1") is None \
            or state["state1"].dtype != torch.uint8:
        return _ORIG["opt1_update_step"](self, group, p, gindex, pindex)

    p.data = p.data.contiguous()
    p.grad = p.grad.contiguous()
    grad = p.grad
    state["step"] += 1
    step = state["step"]
    betas = config["betas"]
    beta1 = float(betas[0])
    beta2 = float(betas[1])
    eps = float(config["eps"])
    lr = float(config["lr"])
    wd = float(config["weight_decay"])
    skip = bool(config["skip_zeros"])
    if not _native_4bit_try(self.optimizer_name, grad, p, state["state1"], None,
                            state["absmax1"], None,
                            beta1, beta2, 0.0, 0.0, eps, step, lr, wd, skip):
        optimizer_update_4bit_blockwise_torch(
            self.optimizer_name,
            grad, p,
            state["state1"], None,
            beta1, beta2, 0.0,
            0.0, eps, int(step), lr,
            state["qmap1"], None,
            state["absmax1"], None,
            wd, 1.0, skip,
        )


# --------------------------------------------------------------------------- #
# AdEMAMix (three EMAs; slow EMA packed into state1 / absmax1 after the fast one)
# --------------------------------------------------------------------------- #
def _ademamix_init_state(self, group, p, gindex, pindex):
    config = self.get_config(gindex, pindex, group)
    if config["optim_bits"] != 4:
        return _ORIG["ademamix_init_state"](self, group, p, gindex, pindex)

    n = p.numel()
    state = self.state[p]
    state["step"] = 0
    if n < config["min_8bit_size"]:
        state["state1"] = self._get_state_double_buffer(p, dtype=torch.float32)
        state["state2"] = self.get_state_buffer(p, dtype=torch.float32)
    else:
        blocks = (n + 255) // 256
        half = (n + 1) // 2
        state["state1"] = torch.zeros(2 * half, dtype=torch.uint8, device=p.device)
        state["state2"] = torch.zeros(half, dtype=torch.uint8, device=p.device)
        state["absmax1"] = torch.zeros(2 * blocks, dtype=torch.float32, device=p.device)
        state["absmax2"] = torch.zeros(blocks, dtype=torch.float32, device=p.device)
        state["qmap1"] = _make_4bit_qmap(p.device)
        state["qmap2"] = _make_4bit_qmap_u(p.device)


def _ademamix_update_step(self, group, p, gindex, pindex):
    config = self.get_config(gindex, pindex, group)
    state = self.state.get(p)
    if config["optim_bits"] != 4 or state is None or state.get("state1") is None \
            or state["state1"].dtype != torch.uint8:
        return _ORIG["ademamix_update_step"](self, group, p, gindex, pindex)

    p.data = p.data.contiguous()
    p.grad = p.grad.contiguous()
    grad = p.grad
    state["step"] += 1
    step = state["step"]

    beta1, beta2, beta3 = config["betas"]
    alpha = config["alpha"]
    t_alpha = config["t_alpha"]
    t_beta3 = config["t_beta3"]
    if t_alpha:
        alpha_t = min(step * alpha / t_alpha, alpha)
    else:
        alpha_t = alpha
    if t_beta3:
        ln_beta1 = math.log(beta1)
        ln_beta3 = math.log(beta3)
        step_scale = step / t_beta3
        beta3_t = min(
            math.exp((ln_beta1 * ln_beta3) / (((1 - step_scale) * ln_beta3) + (step_scale * ln_beta1))),
            beta3,
        )
    else:
        beta3_t = beta3

    beta1 = float(beta1)
    beta2 = float(beta2)
    beta3_t = float(beta3_t)
    alpha_t = float(alpha_t)
    eps = float(config["eps"])
    lr = float(config["lr"])
    wd = float(config["weight_decay"])
    skip = bool(config["skip_zeros"])
    if not _native_4bit_try("ademamix", grad, p, state["state1"], state["state2"],
                            state["absmax1"], state["absmax2"],
                            beta1, beta2, beta3_t, alpha_t, eps, step, lr, wd, skip):
        optimizer_update_4bit_blockwise_torch(
            "ademamix",
            grad, p,
            state["state1"], state["state2"],
            beta1, beta2, beta3_t,
            alpha_t, eps, int(step), lr,
            state["qmap1"], state["qmap2"],
            state["absmax1"], state["absmax2"],
            wd, 1.0, skip,
        )


# --------------------------------------------------------------------------- #
# install / uninstall
# --------------------------------------------------------------------------- #
def installed() -> bool:
    return _INSTALLED


def install() -> bool:
    """Idempotently install the optim_bits=4 support. Returns True if the patch is active."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        import bitsandbytes.functional as F
        from bitsandbytes.optim.ademamix import AdEMAMix
        from bitsandbytes.optim.optimizer import Optimizer1State, Optimizer2State
    except Exception as e:  # noqa: BLE001 - bitsandbytes missing / layout changed
        INSTALL_INFO.update({"installed": False, "reason": "import failed: %r" % (e,)})
        return False

    if hasattr(F, "optimizer_update_4bit_blockwise"):
        # bnb-cpu >= dev17 (or a future upstream) already implements optim_bits=4 itself
        INSTALL_INFO.update({"installed": False,
                             "reason": "bitsandbytes already provides optimizer_update_4bit_blockwise"})
        return False

    _ORIG["opt2_init_state"] = Optimizer2State.init_state
    _ORIG["opt2_update_step"] = Optimizer2State.update_step
    _ORIG["opt1_init_state"] = Optimizer1State.init_state
    _ORIG["opt1_update_step"] = Optimizer1State.update_step
    _ORIG["ademamix_init_state"] = AdEMAMix.init_state
    _ORIG["ademamix_update_step"] = AdEMAMix.update_step

    Optimizer2State.init_state = _opt2_init_state
    Optimizer2State.update_step = _opt2_update_step
    Optimizer1State.init_state = _opt1_init_state
    Optimizer1State.update_step = _opt1_update_step
    AdEMAMix.init_state = _ademamix_init_state
    AdEMAMix.update_step = _ademamix_update_step

    _INSTALLED = True
    INSTALL_INFO.update({"installed": True, "reason": "patched Optimizer2State/Optimizer1State/AdEMAMix"})
    return True


def uninstall() -> bool:
    """Restore the original bitsandbytes methods (chiefly for tests)."""
    global _INSTALLED
    if not _INSTALLED:
        return False
    try:
        from bitsandbytes.optim.ademamix import AdEMAMix
        from bitsandbytes.optim.optimizer import Optimizer1State, Optimizer2State
    except Exception:  # noqa: BLE001
        _INSTALLED = False
        return False
    Optimizer2State.init_state = _ORIG["opt2_init_state"]
    Optimizer2State.update_step = _ORIG["opt2_update_step"]
    Optimizer1State.init_state = _ORIG["opt1_init_state"]
    Optimizer1State.update_step = _ORIG["opt1_update_step"]
    AdEMAMix.init_state = _ORIG["ademamix_init_state"]
    AdEMAMix.update_step = _ORIG["ademamix_update_step"]
    _ORIG.clear()
    _INSTALLED = False
    INSTALL_INFO.update({"installed": False, "reason": "uninstalled"})
    return True
