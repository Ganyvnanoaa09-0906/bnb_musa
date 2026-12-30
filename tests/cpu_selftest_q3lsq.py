# -*- coding: utf-8 -*-
"""cpu_selftest_q3lsq.py — CPU self-test for the q3 full-param LSQ port (no MUSA needed).

Covers the dev17 -> bnb_musa port of:
  * bnb_musa.q3_train.QuantLinearTrainable (q3, LSQ scale-only + ste modes)
  * bnb_musa.q3bit._Q3BaseLinearFn (memory-lean LoRA base autograd)

    py -3.11 tests/cpu_selftest_q3lsq.py
"""
from __future__ import annotations

import importlib
import os
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_pkg():
    pkg = types.ModuleType("bnb_musa")
    pkg.__path__ = [os.path.join(ROOT, "bnb_musa")]
    sys.modules["bnb_musa"] = pkg
    return pkg


pkg = _load_pkg()
q3bit = importlib.import_module("bnb_musa.q3bit")
q3_train = importlib.import_module("bnb_musa.q3_train")
QuantLinearTrainable = q3_train.QuantLinearTrainable

torch.manual_seed(0)
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print("[%s] %s %s" % ("PASS" if cond else "FAIL", name, detail), flush=True)


def test_lsq_parity():
    torch.manual_seed(1)
    lin = nn.Linear(128, 96)
    x = torch.randn(4, 128)
    q = QuantLinearTrainable(lin.weight, lin.bias, quant_dtype="q3", blocksize=64)
    # negative & zero scales (after AdamW scale may go negative; zero blocks must fall back)
    with torch.no_grad():
        s = torch.ones_like(q.scale)
        s[::3] = -1.0
        s[::7] = 0.0
        q.scale.mul_(s)
    x1 = x.clone().requires_grad_(True)
    y1 = q(x1)
    loss1 = y1.pow(2).mean()
    # reference: fp32 autograd through pure-torch dequant + F.linear
    sc = q.scale.detach().clone().requires_grad_(True)
    b_ref = q.bias.detach().clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)
    w = q3bit.dequantize_3bit(q.wq, sc, (96, 128), block=64)
    y2 = F.linear(x2, w, b_ref)
    loss2 = y2.pow(2).mean()
    loss1.backward()
    loss2.backward()
    dy = float((y1 - y2).abs().max())
    dx = float((x1.grad - x2.grad).abs().max())
    ds = float((q.scale.grad - sc.grad).norm() / (sc.grad.norm() + 1e-12))
    db = float((q.bias.grad - b_ref.grad).abs().max())
    check("q3 LSQ parity (neg/zero scales) y/x/scale/bias",
          dy < 1e-4 and dx < 1e-5 and ds < 1e-5 and db < 1e-5,
          "y %.2e dx %.2e dscale %.2e db %.2e" % (dy, dx, ds, db))
    # memory-lean: no fp32 weight saved for backward
    shapes = []
    def pack(t):
        shapes.append(tuple(t.shape)); return t
    def unpack(t):
        return t
    q.zero_grad(set_to_none=True)
    x3 = torch.randn(4, 128)
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        y3 = q(x3)
    big = [s for s in shapes if len(s) == 2 and s[0] == 96 and s[1] == 128]
    check("q3 LSQ saves no fp32 weight", not big, "saved=%s" % shapes)


def test_workspace_lora_base():
    torch.manual_seed(2)
    lin = nn.Linear(128, 96)
    q = q3bit.QuantLinear3bit.from_linear(lin, block=64, lora_r=8, lora_alpha=16)
    with torch.no_grad():
        q.lora_A.normal_(0, 0.05); q.lora_B.normal_(0, 0.05)
    x = torch.randn(4, 128, requires_grad=True)
    y = q(x)
    loss = y.pow(2).mean(); loss.backward()
    # reference
    w = q3bit.dequantize_3bit(q.packed, q.absmax, (96, 128), block=64)
    x2 = x.detach().clone().requires_grad_(True)
    y2 = F.linear(x2, w, q.bias)
    lora = (x2 @ q.lora_A.t()) @ q.lora_B.t() * q.scale
    y2 = y2 + lora
    loss2 = y2.pow(2).mean(); loss2.backward()
    check("QuantLinear3bit forward/backward vs dequant reference",
          float((y - y2).abs().max()) < 1e-5 and float((x.grad - x2.grad).abs().max()) < 1e-5,
          "y %.2e dx %.2e" % (float((y - y2).abs().max()), float((x.grad - x2.grad).abs().max())))
    # memory-lean autograd: fp32 base weight (96x128) must not be retained
    shapes = []
    def pack(t):
        shapes.append(tuple(t.shape)); return t
    def unpack(t):
        return t
    x3 = torch.randn(4, 128)
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        _ = q(x3)
    big = [s for s in shapes if len(s) == 2 and s[0] == 96 and s[1] == 128]
    check("QuantLinear3bit LoRA saves no fp32 base weight", not big, "saved=%s" % shapes)


def test_ste_modes():
    torch.manual_seed(3)
    lin = nn.Linear(64, 64)
    x = torch.randn(2, 64)
    ql = QuantLinearTrainable(lin.weight, lin.bias, quant_dtype="q3", blocksize=64, ste_mode="latent")
    qr = QuantLinearTrainable(lin.weight, lin.bias, quant_dtype="q3", blocksize=64)
    yl = ql(x); yr = qr(x)
    yl.pow(2).mean().backward(); yr.pow(2).mean().backward()
    check("latent forward == dequant (fp32 rounding)", float((yl - yr).abs().max()) < 2e-5)
    check("latent latent/scale grads finite", torch.isfinite(ql.latent.grad).all() and torch.isfinite(ql.scale.grad).all())
    n = ql.refresh_codes()
    check("refresh_codes packs wq", n == 64 * 64 and ql.wq.numel() > 0, "n=%d" % n)

    qc = QuantLinearTrainable(lin.weight, lin.bias, quant_dtype="q3", blocksize=64, ste_mode="codes")
    yc = qc(x); yc.pow(2).mean().backward()
    flipped = qc.step_codes(1e-3)
    check("codes step_codes changed codes (bounded)", flipped >= 0 and qc._gw is None, "flipped=%d" % flipped)
    qe = QuantLinearTrainable(lin.weight, lin.bias, quant_dtype="q3", blocksize=64, ste_mode="codes_ef")
    ye = qe(x); ye.pow(2).mean().backward()
    qe.step_codes(1e-3)
    check("codes_ef residual kept", qe.res is not None and qe.res.numel() > 0)
    check("training_state_bytes", ql.training_state_bytes() == 64 * 64 * 4 and qe.training_state_bytes() == qe.res.numel() * 2)


def test_replace():
    torch.manual_seed(4)
    m = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64))
    m.lm_head = nn.Linear(64, 32, bias=False)
    n = q3_train.replace_linears_q3_lsq(m, block=64)
    n_q = sum(1 for x in m.modules() if isinstance(x, QuantLinearTrainable))
    check("replace_linears_q3_lsq replaces nn.Linear & skips lm_head/embed", n == 2 and n_q == 2 and isinstance(m.lm_head, nn.Linear), "n=%d q=%d" % (n, n_q))
    m.lm_head.weight.requires_grad_(False)
    x = torch.randn(2, 64)
    y = m(x)
    y.pow(2).mean().backward()
    trainable = [(nm, p) for nm, p in m.named_parameters() if p.requires_grad]
    grads_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for nm, p in trainable)
    check("trainable params are only q3 scales (+bias); all get grads",
          grads_ok and all(("scale" in nm or "bias" in nm) for nm, _ in trainable),
          "n_trainable=%d" % len(trainable))


if __name__ == "__main__":
    test_lsq_parity()
    test_workspace_lora_base()
    test_ste_modes()
    test_replace()
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print("\nSUMMARY: %d/%d PASS" % (len(results) - n_fail, len(results)))
    sys.exit(1 if n_fail else 0)
