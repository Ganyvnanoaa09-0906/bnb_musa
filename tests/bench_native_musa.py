# -*- coding: utf-8 -*-
"""bench_native_musa.py — run the SAME workload with BNB_MUSA_NATIVE=1 (native MUSA kernels)
or BNB_MUSA_NATIVE=0 (pure-torch bnb_musa), save outputs + timings for comparison.

Usage (on MTT S4000):
  BNB_MUSA_NATIVE=0 python bench_native_musa.py   -> compare_0.pt
  BNB_MUSA_NATIVE=1 python bench_native_musa.py   -> compare_1.pt
then:  python compare_native_results.py
"""
import os
import sys
import time

sys.path.insert(0, os.environ.get("BNB_MUSA_PATH", "/root/autodl-tmp/bnb_musa_v3"))
import torch
import bnb_musa
from bnb_musa import native, q3bit
import bitsandbytes as bnb
import torch.nn as nn
import torch.nn.functional as F

MODE = "1" if native.available() else "0"
OUT_DIR = os.environ.get("BNB_MUSA_OUT", "/root/autodl-tmp/musa_native")
torch.manual_seed(0)
DEV = "musa"
print("mode:", MODE, "| native status:", native.status(), "| bnb_musa", bnb_musa.__version__)


def sync():
    torch.musa.synchronize()


def timeit(fn, warmup=2, iters=5):
    for _ in range(warmup):
        r = fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        r = fn()
    sync()
    dt = (time.perf_counter() - t0) / iters
    return dt, r


res = {}
T = {}

# ---------------------------------------------------------------------------
# A) correctness tensors (deterministic)
# ---------------------------------------------------------------------------
print("== correctness runs ==")
g = torch.Generator(device="cpu").manual_seed(123)
w = torch.randn(1024, 1024, generator=g).to(device=DEV, dtype=torch.bfloat16)

for qt in ("nf4", "fp4"):
    for bs in (64, 128):
        packed, st = bnb.functional.quantize_4bit(w, blocksize=bs, quant_type=qt)
        dq = bnb.functional.dequantize_4bit(packed, st)
        res["q4_%s_%d_packed" % (qt, bs)] = packed.cpu()
        res["q4_%s_%d_absmax" % (qt, bs)] = st.absmax.cpu()
        res["q4_%s_%d_dq" % (qt, bs)] = dq.float().cpu()
        if qt == "nf4" and bs == 64:
            # non-multiple shape & fp32 input
            w2 = torch.randn(37, 53, generator=g).to(device=DEV, dtype=torch.float32)
            p2, s2 = bnb.functional.quantize_4bit(w2, blocksize=64, quant_type="nf4")
            d2 = bnb.functional.dequantize_4bit(p2, s2)
            res["q4_odd_packed"] = p2.cpu()
            res["q4_odd_absmax"] = s2.absmax.cpu()
            res["q4_odd_dq"] = d2.float().cpu()
            p2f, s2f = bnb.functional.quantize_4bit(w2, blocksize=64, quant_type="fp4")
            res["q4_odd_fp4_packed"] = p2f.cpu()
            res["q4_odd_fp4_absmax"] = s2f.absmax.cpu()

# fused gemm_4bit via the torch.ops entry point (the path Linear4bit uses), bf16
x = torch.randn(64, 1024, generator=g).to(device=DEV, dtype=torch.bfloat16)
packed, st = bnb.functional.quantize_4bit(w, blocksize=64, quant_type="nf4")
out_g = torch.ops.bitsandbytes.gemm_4bit.default(x, packed, (1024, 1024), st.absmax, 64, "nf4")
res["gemm4_bf16_nf4"] = out_g.float().cpu()
# fp32 + fp16 gemm
xf = x.float()
out_gf = torch.ops.bitsandbytes.gemm_4bit.default(xf, packed, (1024, 1024), st.absmax, 64, "nf4")
res["gemm4_f32_nf4"] = out_gf.float().cpu()
xh = x.half()
out_gh = torch.ops.bitsandbytes.gemm_4bit.default(xh, packed, (1024, 1024), st.absmax, 64, "nf4")
res["gemm4_f16_nf4"] = out_gh.float().cpu()

# Linear4bit end-to-end forward/backward
lin = bnb.nn.Linear4bit(512, 256, bias=True, compute_dtype=torch.bfloat16, quant_type="nf4", compress_statistics=True).to(DEV)
xl = torch.randn(8, 512, generator=g).to(device=DEV, dtype=torch.bfloat16).requires_grad_(True)
yl = lin(xl)
yl.float().pow(2).mean().backward()
res["lin4_out"] = yl.detach().float().cpu()
res["lin4_grad"] = xl.grad.float().cpu()
print("  linear4bit fwd/bwd done")

# q3bit
w3 = torch.randn(1024, 1024, generator=g).to(DEV, dtype=torch.float32)
p3, a3 = q3bit.quantize_3bit(w3, block=64)
dq3 = q3bit.dequantize_3bit(p3, a3, w3.shape, block=64)
res["q3_packed"] = p3.cpu()
res["q3_absmax"] = a3.cpu()
res["q3_dq"] = dq3.cpu()
x3 = torch.randn(64, 1024, generator=g).to(DEV)
y3 = q3bit.gemm_3bit(x3, p3, a3, block=64)
res["q3_gemm"] = y3.cpu()
dy3 = torch.randn(64, 1024, generator=g).to(DEV)
t3 = q3bit.gemm_3bit_transposed(dy3, p3, a3, block=64)
res["q3_gemm_t"] = t3.cpu()
# bf16 input 3bit gemm
y3b = q3bit.gemm_3bit(x3.to(torch.bfloat16), p3, a3, block=64)
res["q3_gemm_bf16"] = y3b.cpu()
# QuantLinear3bit fwd + bwd
ql = q3bit.QuantLinear3bit.from_linear(nn.Linear(256, 128, bias=True).to(DEV), block=64, lora_r=8, lora_alpha=16, )
with torch.no_grad():
    ql.lora_B.normal_(0, 0.02)
xq = torch.randn(4, 256, generator=g).to(DEV).requires_grad_(True)
oq = ql(xq)
oq.pow(2).mean().backward()
res["q3lin_out"] = oq.detach().cpu()
res["q3lin_grad_x"] = xq.grad.cpu()
res["q3lin_grad_A"] = ql.lora_A.grad.cpu()
res["q3lin_grad_B"] = ql.lora_B.grad.cpu()
print("  q3bit done")

# ---------------------------------------------------------------------------
# B) timings
# ---------------------------------------------------------------------------
print("== timings ==")
# B1 quantize_4bit 1024x1024 bf16 nf4
dt, r = timeit(lambda: bnb.functional.quantize_4bit(w, blocksize=64, quant_type="nf4"), warmup=2, iters=10)
T["q4_quant_1024x1024_bf16_nf4_ms"] = dt * 1e3
# B2 dequantize_4bit 1024x1024 -> fp32
dt, r = timeit(lambda: bnb.functional.dequantize_4bit(r[0], r[1]) if False else torch.ops.bitsandbytes.dequantize_4bit.default(packed, st.absmax, 64, "nf4", (1024, 1024), torch.float32), warmup=2, iters=10)
T["q4_dequant_1024x1024_f32_ms"] = dt * 1e3

# B3 gemm_4bit bf16: (M=64,N=1024,K=1024) and (M=128,N=2048,K=2048)
dt, r = timeit(lambda: torch.ops.bitsandbytes.gemm_4bit.default(x, packed, (1024, 1024), st.absmax, 64, "nf4"), warmup=2, iters=10)
T["gemm4_bf16_64x1024x1024_ms"] = dt * 1e3

w_big = torch.randn(2048, 2048, generator=g).to(device=DEV, dtype=torch.bfloat16)
p_big, s_big = bnb.functional.quantize_4bit(w_big, blocksize=64, quant_type="nf4")
x_big = torch.randn(128, 2048, generator=g).to(device=DEV, dtype=torch.bfloat16)
dt, rbig = timeit(lambda: torch.ops.bitsandbytes.gemm_4bit.default(x_big, p_big, (2048, 2048), s_big.absmax, 64, "nf4"), warmup=1, iters=5)
T["gemm4_bf16_128x2048x2048_ms"] = dt * 1e3
res["gemm4_big"] = rbig.float().cpu()

# B4 Linear4bit forward 1024x1024 (bf16, batch 2) — the v0.1 benchmark
lin2 = bnb.nn.Linear4bit(1024, 1024, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4").to(DEV)
x2 = torch.randn(2, 1024, generator=g).to(DEV, dtype=torch.bfloat16)
with torch.no_grad():
    dt, _ = timeit(lambda: lin2(x2), warmup=2, iters=10)
T["linear4bit_fwd_b2_1024x1024_ms"] = dt * 1e3

# B5 q3bit dequant 1024x1024 & 2048x2048 f32
dt, _ = timeit(lambda: q3bit.dequantize_3bit(p3, a3, (1024, 1024), block=64), warmup=2, iters=10)
T["q3_dequant_1024x1024_ms"] = dt * 1e3
w3b = torch.randn(2048, 2048, generator=g).to(DEV, dtype=torch.float32)
p3b, a3b = q3bit.quantize_3bit(w3b, block=64)
dt, _ = timeit(lambda: q3bit.dequantize_3bit(p3b, a3b, (2048, 2048), block=64), warmup=2, iters=5)
T["q3_dequant_2048x2048_ms"] = dt * 1e3
# B6 q3bit gemm 64x1024x1024 & 128x2048x2048
dt, _ = timeit(lambda: q3bit.gemm_3bit(x3, p3, a3, block=64), warmup=2, iters=10)
T["q3_gemm_64x1024x1024_ms"] = dt * 1e3
x3b = torch.randn(128, 2048, generator=g).to(DEV)
dt, _ = timeit(lambda: q3bit.gemm_3bit(x3b, p3b, a3b, block=64), warmup=1, iters=5)
T["q3_gemm_128x2048x2048_ms"] = dt * 1e3
dt, _ = timeit(lambda: q3bit.gemm_3bit_transposed(dy3, p3, a3, block=64), warmup=2, iters=10)
T["q3_gemm_t_64x1024x1024_ms"] = dt * 1e3

print("\n=== timings (mode %s) ===" % MODE)
for k, v in T.items():
    print("  %-40s %9.3f ms" % (k, v))
torch.save({"mode": MODE, "results": res, "timings": T}, os.path.join(OUT_DIR, "compare_%s.pt" % MODE))
print("saved", os.path.join(OUT_DIR, "compare_%s.pt" % MODE))
