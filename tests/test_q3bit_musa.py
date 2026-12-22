# -*- coding: utf-8 -*-
"""test_q3bit_musa.py — MUSA 上 q3bit（2/3-bit 量化 + GEMM + QuantLinear3bit/LoRA）对拍。"""
import sys, time, traceback
sys.path.insert(0, "/root/autodl-tmp/bnb_musa_v2")
import torch
import torch.nn as nn
import torch.nn.functional as F
import bnb_musa
from bnb_musa import q3bit

print("bnb_musa", bnb_musa.__version__, "｜ q3bit file:", q3bit.__file__)
print("native_available():", q3bit.native_available(), "（应为 False → 纯 torch 路径）")
torch.manual_seed(0)

print("\n===== 1) pack_3bit / unpack_3bit 往返 =====")
codes = torch.randint(0, 8, (37, 64), dtype=torch.uint8).to("musa")
pk = q3bit.pack_3bit(codes)
ub = q3bit.unpack_3bit(pk, 64)
print("  codes", tuple(codes.shape), "-> packed", tuple(pk.shape), pk.dtype, "unpack", tuple(ub.shape), "| equal:", bool((ub == codes).all()), "| device:", pk.device, ub.device)

print("\n===== 2) quantize_3bit / dequantize_3bit =====")
w = torch.randn(512, 512, device="musa", dtype=torch.float32)
pk3, am3 = q3bit.quantize_3bit(w, block=64)
dq3 = q3bit.dequantize_3bit(pk3, am3, w.shape, block=64)
rel = ((dq3 - w).norm() / w.norm()).item()
print("  3bit: packed", tuple(pk3.shape), pk3.dtype, "absmax", tuple(am3.shape), am3.dtype, "| dq", tuple(dq3.shape), dq3.dtype, dq3.device, "| rel_err %.4f" % rel)
print("  3bit storage: packed %.1f B + absmax %.1f B = %.1f B / %d weights = %.3f B/param (fp32 = 4.0)" % (
    pk3.numel() * pk3.element_size(), am3.numel() * am3.element_size(),
    pk3.numel() * pk3.element_size() + am3.numel() * am3.element_size(), w.numel(),
    (pk3.numel() * pk3.element_size() + am3.numel() * am3.element_size()) / w.numel()))

# 3-bit block=128
pk3b, am3b = q3bit.quantize_3bit(w, block=128)
dq3b = q3bit.dequantize_3bit(pk3b, am3b, w.shape, block=128)
print("  3bit block=128: rel_err %.4f" % ((dq3b - w).norm() / w.norm()).item())

# 2-bit
pk2, am2 = q3bit.quantize_2bit(w, block=64)
dq2 = q3bit.dequantize_2bit(pk2, am2, w.shape, block=64)
print("  2bit: packed", tuple(pk2.shape), "absmax", tuple(am2.shape), "| dq", tuple(dq2.shape), dq2.dtype, dq2.device, "| rel_err %.4f" % ((dq2 - w).norm() / w.norm()).item(),
      "| %.3f B/param" % ((pk2.numel() + am2.numel() * 4) / w.numel()))

# 非对齐 shape（pad 路径）
w2 = torch.randn(37, 53, device="musa", dtype=torch.float32)
pk2s, am2s = q3bit.quantize_3bit(w2, block=64)
dq2s = q3bit.dequantize_3bit(pk2s, am2s, w2.shape, block=64)
print("  non-aligned (37,53): OK | shape", tuple(dq2s.shape), dq2s.dtype, "| rel_err %.4f" % ((dq2s - w2).norm() / w2.norm()).item())

print("\n===== 3) gemm_3bit / gemm_3bit_transposed =====")
x = torch.randn(8, 512, device="musa")
y = q3bit.gemm_3bit(x, pk3, am3, block=64)
yref = x.float() @ dq3.t()
wtrue = x @ w.t()
print("  gemm_3bit:", tuple(y.shape), y.dtype, y.device, "| vs x@dequant.T maxdiff %.2e" % (y - yref).abs().max().item(), "| vs full-precision rel_err %.4f" % ((y - wtrue).norm() / wtrue.norm()).item())
yt = q3bit.gemm_3bit_transposed(y, pk3, am3, block=64)
ytref = y @ dq3
print("  gemm_3bit_transposed:", tuple(yt.shape), yt.dtype, "| vs y@dequant maxdiff %.2e" % (yt - ytref).abs().max().item())

print("\n===== 4) QuantLinear3bit：from_linear / forward / backward / no_grad =====")
try:
    lin = nn.Linear(256, 128, bias=True).to("musa")
    with torch.no_grad():
        lin.weight.normal_(0, 0.02); lin.bias.normal_(0, 0.02)
    ql = q3bit.QuantLinear3bit.from_linear(lin, block=64, lora_r=8, lora_alpha=16)
    with torch.no_grad():   # lora_B 默认全 0 → 会让 A 的梯度为 0；随机化后梯度对拍才有意义
        ql.lora_B.normal_(0, 0.02)
    print("  packed", tuple(ql.packed.shape), ql.packed.device, "| absmax", tuple(ql.absmax.shape), ql.absmax.device, "| lora_A", tuple(ql.lora_A.shape), ql.lora_A.device, "| lora_B", tuple(ql.lora_B.shape))
    xq = torch.randn(4, 256, device="musa", requires_grad=True)
    out = ql(xq)
    wdq = ql.weight()
    base_ref = F.linear(xq.detach(), wdq, ql.bias.detach())
    lora_ref = (xq.detach() @ ql.lora_A.detach().t()) @ ql.lora_B.detach().t() * ql.scale
    ref = base_ref + lora_ref
    print("  forward:", tuple(out.shape), out.dtype, "| vs manual ref rel_err %.2e" % ((out.detach() - ref).norm() / ref.norm()).item())
    loss = out.pow(2).mean(); loss.backward()
    print("  backward: x.grad %s finite=%s | A.grad finite=%s | B.grad finite=%s | packed.grad=%s | requires_grad(A,B)=%s,%s" % (
        tuple(xq.grad.shape), bool(torch.isfinite(xq.grad).all()),
        ql.lora_A.grad is not None and bool(torch.isfinite(ql.lora_A.grad).all()),
        ql.lora_B.grad is not None and bool(torch.isfinite(ql.lora_B.grad).all()),
        getattr(ql.packed, "grad", None), ql.lora_A.requires_grad, ql.lora_B.requires_grad))
    # fp32 参考梯度 cos
    xr = xq.detach().clone().requires_grad_(True)
    Ar = ql.lora_A.detach().clone().requires_grad_(True)
    Br = ql.lora_B.detach().clone().requires_grad_(True)
    ref2 = F.linear(xr, wdq.detach(), ql.bias.detach()) + (xr @ Ar.t()) @ Br.t() * ql.scale
    ref2.pow(2).mean().backward()
    for nm, a, b in (("x", xq.grad, xr.grad), ("A", ql.lora_A.grad, Ar.grad), ("B", ql.lora_B.grad, Br.grad)):
        cos = F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
        print("    grad cos(%s) = %.6f | rel_err %.4f" % (nm, cos, ((a - b).norm() / b.norm()).item()))
    # no_grad 路径（gemm_3bit）
    ql.eval()
    with torch.no_grad():
        out_ng = ql(xq.detach())
    print("  no_grad forward: rel diff vs grad-path output %.2e | shape %s" % (((out_ng - out.detach()).norm() / out.detach().norm()).item(), tuple(out_ng.shape)))

    print("\n===== 5) QuantLinear3bit LoRA 用 AdamW4bit 训练几步 =====")
    from bnb_musa.optim4bit import AdamW4bit
    ql.train()
    opt = AdamW4bit([ql.lora_A, ql.lora_B], lr=1e-2, weight_decay=0.0)
    losses = []
    for it in range(5):
        opt.zero_grad()
        o = ql(xq.detach())
        l = o.pow(2).mean()
        l.backward()
        opt.step()
        losses.append(round(float(l), 4))
    print("  losses:", losses, "| state_bytes:", opt.state_bytes(), "| finite:", all(torch.isfinite(p).all().item() for p in (ql.lora_A, ql.lora_B)))
except Exception as e:  # noqa: BLE001
    print("  QuantLinear3bit FAIL:", type(e).__name__, str(e)[:400]); traceback.print_exc(limit=6)

print("\n===== 6) convert_linears_3bit（MLP，skip 最后一层）=====")
try:
    model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 64), nn.Linear(64, 16)).to("musa")
    nrep = q3bit.convert_linears_3bit(model, block=64, lora_r=4, lora_alpha=8, skip_names=("3",))
    print("  replaced:", nrep, "| types:", [type(m).__name__ for m in model])
    xm = torch.randn(3, 128, device="musa")
    om = model(xm); lm = om.pow(2).mean(); lm.backward()
    tr = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    print("  forward/backward OK | out", tuple(om.shape), "| trainable tensors:", len(tr), "| trainable params:", sum(p for _, p in tr), "| loss %.4f" % float(lm))
except Exception as e:  # noqa: BLE001
    print("  convert FAIL:", type(e).__name__, str(e)[:300]); traceback.print_exc(limit=5)

print("\n===== 7) bf16 QuantLinear3bit =====")
try:
    linb = nn.Linear(128, 64, bias=True).to(device="musa", dtype=torch.bfloat16)
    qlb = q3bit.QuantLinear3bit.from_linear(linb, block=64, lora_r=4, lora_alpha=8)
    xb = torch.randn(2, 128, device="musa", dtype=torch.bfloat16, requires_grad=True)
    ob = qlb(xb)
    print("  bf16 grad-path:", tuple(ob.shape), ob.dtype, "finite=", bool(torch.isfinite(ob).all()))
    ob.float().mean().backward()
    print("  bf16 backward: x.grad finite=%s dtype=%s | A.grad finite=%s" % (bool(torch.isfinite(xb.grad).all()), xb.grad.dtype, bool(torch.isfinite(qlb.lora_A.grad).all())))
except Exception as e:  # noqa: BLE001
    print("  bf16 FAIL:", type(e).__name__, str(e)[:300]); traceback.print_exc(limit=5)
print("\nDONE")
