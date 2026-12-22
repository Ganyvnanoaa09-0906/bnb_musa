# -*- coding: utf-8 -*-
"""test_bnb_musa_3.py — 梯度正确性 / 大层 / Adam8bit 尝试 / PEFT 可用性。"""
import sys, time, traceback
sys.path.insert(0, "/root/autodl-tmp")
import torch
import bnb_musa
import bitsandbytes as bnb
import torch.nn.functional as F

torch.manual_seed(0)

print("===== A) grad 数值对比（x.grad vs fp32 autograd 参考）=====")
lin = bnb.nn.Linear4bit(256, 128, bias=True, compute_dtype=torch.bfloat16, quant_type="nf4", compress_statistics=True).to("musa")
x = torch.randn(4, 256, device="musa", dtype=torch.bfloat16, requires_grad=True)
out = lin(x)
loss = out.float().pow(2).mean()
loss.backward()
wdq = bnb.functional.dequantize_4bit(lin.weight.data, lin.weight.quant_state).float().detach()
xr = x.detach().float().clone().requires_grad_(True)
ref_out = F.linear(xr, wdq, lin.bias.detach().float())
ref_loss = ref_out.pow(2).mean()
ref_loss.backward()
g1, g2 = x.grad.float(), xr.grad.float()
cos = F.cosine_similarity(g1.flatten(), g2.flatten(), dim=0).item()
rel = ((g1 - g2).norm() / g2.norm()).item()
print("  grad cos=%.5f rel_err=%.4f ｜ out rel_err=%.4f" % (cos, rel, ((out.float()-ref_out).norm()/ref_out.norm()).item()))

print("\n===== B) 大层 1024x1024 nf4 前向（计时）=====")
lin2 = bnb.nn.Linear4bit(1024, 1024, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4").to("musa")
x2 = torch.randn(2, 1024, device="musa", dtype=torch.bfloat16)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(3):
    y2 = lin2(x2)
torch.cuda.synchronize()
dt = (time.time() - t0) / 3
w2 = bnb.functional.dequantize_4bit(lin2.weight.data, lin2.weight.quant_state).float()
ref2 = F.linear(x2.float(), w2)
print("  out %s %s ｜ %.1f ms/次 ｜ rel_err %.4f ｜ finite=%s" % (tuple(y2.shape), y2.dtype, dt*1000, ((y2.float()-ref2).norm()/ref2.norm()).item(), bool(torch.isfinite(y2).all())))

print("\n===== C) Adam8bit 尝试 =====")
try:
    p = torch.nn.Parameter(torch.randn(64, 64, device="musa"))
    opt = bnb.optim.Adam8bit([p], lr=1e-3)
    p.grad = torch.randn_like(p)
    opt.step()
    print("  Adam8bit step OK ｜ p finite=%s" % bool(torch.isfinite(p).all()))
except Exception as e:
    print("  Adam8bit FAIL %s: %s" % (type(e).__name__, str(e)[:240]))

print("\n===== D) PEFT 可用? =====")
try:
    import peft
    print("  peft", peft.__version__)
except Exception as e:
    print("  peft not available:", type(e).__name__, str(e)[:80])

print("\n===== E) 3D 输入 / bias=None =====")
try:
    lin3 = bnb.nn.Linear4bit(128, 64, bias=False, compute_dtype=torch.float16, quant_type="fp4").to("musa")
    x3 = torch.randn(2, 5, 128, device="musa", dtype=torch.float16)
    y3 = lin3(x3)
    print("  3D fp4 OK:", tuple(y3.shape), y3.dtype, bool(torch.isfinite(y3).all()))
except Exception as e:
    print("  3D FAIL", type(e).__name__, str(e)[:200])
print("DONE")
