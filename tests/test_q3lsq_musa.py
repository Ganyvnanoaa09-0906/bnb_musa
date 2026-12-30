# -*- coding: utf-8 -*-
"""test_q3lsq_musa.py — on-device checks for the v0.5.0 q3 LSQ + LoRA port (MTT S4000 / MUSA).

Run on the MUSA machine from the repo root:
    python tests/test_q3lsq_musa.py
"""
from __future__ import annotations

import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import bnb_musa
from bnb_musa import q3bit
from bnb_musa.q3_train import QuantLinearTrainable, replace_linears_q3_lsq

DEV = "musa"
assert torch.musa.is_available(), "MUSA device required"
print("device:", torch.musa.get_device_name(0), "| native_available:", q3bit.native_available(), flush=True)

torch.manual_seed(0)
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print("[%s] %s %s" % ("PASS" if cond else "FAIL", name, detail), flush=True)


def test_lsq_musa_vs_cpu():
    torch.manual_seed(1)
    lin = nn.Linear(128, 96)
    x = torch.randn(4, 128)
    q_cpu = QuantLinearTrainable(lin.weight, lin.bias, quant_dtype="q3", blocksize=64)
    with torch.no_grad():
        s = torch.ones_like(q_cpu.scale); s[::3] = -1.0; s[::7] = 0.0
        q_cpu.scale.mul_(s)
    q_m = copy.deepcopy(q_cpu).to(DEV)
    x_c = x.clone().requires_grad_(True)
    x_m = x.clone().to(DEV).requires_grad_(True)
    y_c = q_cpu(x_c); y_m = q_m(x_m)
    loss_c = y_c.pow(2).mean(); loss_m = y_m.pow(2).mean()
    loss_c.backward(); loss_m.backward()
    y_m_c = y_m.detach().cpu(); xg_m = x_m.grad.detach().cpu(); sg_m = q_m.scale.grad.detach().cpu()
    dy = float((y_m_c - y_c.detach()).abs().max())
    dx = float((xg_m - x_c.grad).abs().max())
    ds = float((sg_m - q_cpu.scale.grad).norm() / (q_cpu.scale.grad.norm() + 1e-12))
    db = float((q_m.bias.grad.detach().cpu() - q_cpu.bias.grad).abs().max())
    check("LSQ q3 on MUSA vs CPU (neg/zero scales): y/dx/dscale/dbias",
          dy < 2e-3 and dx < 2e-3 and ds < 2e-2 and db < 2e-3,
          "y %.2e dx %.2e dscale %.2e db %.2e" % (dy, dx, ds, db))
    # fused native gemm forward should be what runs for in_f=128 on musa
    shapes = []
    def pack(t):
        shapes.append(tuple(t.shape)); return t
    def unpack(t):
        return t
    q_m.zero_grad(set_to_none=True)
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        _ = q_m(x.clone().to(DEV))
    big = [s for s in shapes if len(s) == 2 and s[0] == 96 and s[1] == 128]
    check("no fp32 weight saved in MUSA autograd", not big, "saved=%s" % shapes)


def test_lora_base_musa():
    torch.manual_seed(2)
    lin = nn.Linear(128, 96)
    q_cpu = q3bit.QuantLinear3bit.from_linear(lin, block=64, lora_r=8, lora_alpha=16)
    with torch.no_grad():
        q_cpu.lora_A.normal_(0, 0.05); q_cpu.lora_B.normal_(0, 0.05)
    q_m = copy.deepcopy(q_cpu).to(DEV)
    x = torch.randn(4, 128)
    x_c = x.clone().requires_grad_(True); x_m = x.clone().to(DEV).requires_grad_(True)
    y_c = q_cpu(x_c); loss_c = y_c.pow(2).mean(); loss_c.backward()
    y_m = q_m(x_m); loss_m = y_m.pow(2).mean(); loss_m.backward()
    dy = float((y_m.detach().cpu() - y_c.detach()).abs().max())
    dx = float((x_m.grad.detach().cpu() - x_c.grad).abs().max())
    ga = float((q_m.lora_A.grad.detach().cpu() - q_cpu.lora_A.grad).abs().max())
    gb = float((q_m.lora_B.grad.detach().cpu() - q_cpu.lora_B.grad).abs().max())
    check("LoRA QuantLinear3bit on MUSA vs CPU: y/dx/dA/dB",
          dy < 2e-3 and dx < 2e-3 and ga < 2e-2 and gb < 2e-2,
          "y %.2e dx %.2e dA %.2e dB %.2e" % (dy, dx, ga, gb))
    # no_grad path uses fused gemm_3bit on MUSA
    with torch.no_grad():
        y_ng = q_m(x.clone().to(DEV))
    check("no_grad fused gemm path on MUSA", float((y_ng.detach().cpu() - y_c.detach()).abs().max()) < 2e-3)


def test_replace_and_ste_musa():
    torch.manual_seed(3)
    m = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64))
    n = replace_linears_q3_lsq(m, block=64)
    check("replace_linears_q3_lsq", n == 2, "n=%d" % n)
    m = m.to(DEV)
    x = torch.randn(2, 64, device=DEV)
    y = m(x); y.pow(2).mean().backward()
    ok = all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in m.parameters() if p.requires_grad)
    check("forward/backward on MUSA after replace", ok)
    ql = QuantLinearTrainable(torch.randn(64, 64), None, quant_dtype="q3", blocksize=64, ste_mode="latent").to(DEV)
    yl = ql(x); yl.pow(2).mean().backward()
    check("latent ste mode on MUSA", torch.isfinite(ql.latent.grad).all().item() and torch.isfinite(ql.scale.grad).all().item())


def bench_layers():
    """8B-like q3 LSQ layer fwd+bwd time on MUSA (single layer, median of 5)."""
    print("== MUSA layer bench (QuantLinearTrainable q3 LSQ, fwd+bwd) ==", flush=True)
    for label, N, K in [("q/o", 4096, 4096), ("gate/up", 12288, 4096), ("down", 4096, 12288)]:
        torch.manual_seed(0)
        w = torch.randn(N, K)
        q = QuantLinearTrainable(w, None, quant_dtype="q3", blocksize=64).to(DEV)
        for M in (1, 32):
            x = torch.randn(M, K, device=DEV)
            # warm
            y = q(x); y.pow(2).mean().backward(); q.zero_grad(set_to_none=True)
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                y = q(x); y.pow(2).mean().backward()
                q.zero_grad(set_to_none=True)
                ts.append(time.perf_counter() - t0)
            ts.sort()
            print("  %-8s N=%-6d K=%-6d M=%-2d  %.3f ms/step" % (label, N, K, M, ts[len(ts) // 2] * 1e3), flush=True)
            del x, y
        del w, q
        torch.musa.empty_cache() if hasattr(torch.musa, "empty_cache") else None


if __name__ == "__main__":
    test_lsq_musa_vs_cpu()
    test_lora_base_musa()
    test_replace_and_ste_musa()
    bench_layers()
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print("\nSUMMARY: %d/%d PASS" % (len(results) - n_fail, len(results)))
    raise SystemExit(1 if n_fail else 0)
