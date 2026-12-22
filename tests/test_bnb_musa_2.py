# -*- coding: utf-8 -*-
"""test_bnb_musa.py — MUSA 上 bnb 功能验证（4bit/8bit/backward）。"""
import sys
import time
import traceback

sys.path.insert(0, "/root/autodl-tmp")
import torch  # noqa: E402
import bnb_musa  # noqa: E402

info = {k: v for k, v in bnb_musa._INFO.items() if k != "registered"}
print("info:", info)
if bnb_musa._INFO.get("failed"):
    print("failed:", bnb_musa._INFO["failed"])
import bitsandbytes as bnb  # noqa: E402

torch.manual_seed(0)
print("torch", torch.__version__, "device", torch.device("musa"))


def relerr(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-8)).item()


print("\n===== 1) functional 4bit quantize/dequantize =====")
x = torch.randn(256, 256, device="musa", dtype=torch.bfloat16)
for qtype in ("nf4", "fp4"):
    for cs in (False, True):
        try:
            q, st = bnb.functional.quantize_4bit(x, blocksize=64, quant_type=qtype, compress_statistics=cs)
            dq = bnb.functional.dequantize_4bit(q, st)
            print("  %-4s compress=%-5s OK ｜ q %s %s ｜ dq %s %s ｜ rel_err %.4f"
                  % (qtype, cs, tuple(q.shape), q.dtype, tuple(dq.shape), dq.dtype, relerr(dq, x)))
        except Exception as e:  # noqa: BLE001
            print("  %-4s compress=%-5s FAIL %s: %s" % (qtype, cs, type(e).__name__, str(e)[:300]))
            traceback.print_exc(limit=4)

print("\n===== 2) Linear4bit forward / backward =====")
for qtype in ("nf4", "fp4"):
    for cs in (False, True):
        try:
            lin = bnb.nn.Linear4bit(256, 128, bias=True, compute_dtype=torch.bfloat16,
                                    quant_type=qtype, compress_statistics=cs).to("musa")
            w = lin.weight
            xin = torch.randn(4, 256, device="musa", dtype=torch.bfloat16, requires_grad=True)
            out = lin(xin)
            # fp32 reference
            wdq = bnb.functional.dequantize_4bit(w.data, w.quant_state).float()
            ref = torch.nn.functional.linear(xin.detach().float(), wdq, lin.bias.detach().float())
            print("  %-4s compress=%-5s OK ｜ out %s %s ｜ finite=%s ｜ rel_err vs fp32 %.4f"
                  % (qtype, cs, tuple(out.shape), out.dtype, bool(torch.isfinite(out).all()),
                     relerr(out, ref)))
            (out.float().pow(2).mean()).backward()
            g = xin.grad
            print("      backward: x.grad %s finite=%s norm=%.4f ｜ w.grad=%s"
                  % (tuple(g.shape) if g is not None else None,
                     bool(torch.isfinite(g).all()) if g is not None else None,
                     g.float().norm().item() if g is not None else -1,
                     None if w.grad is None else tuple(w.grad.shape)))
        except Exception as e:  # noqa: BLE001
            print("  %-4s compress=%-5s FAIL %s: %s" % (qtype, cs, type(e).__name__, str(e)[:300]))
            traceback.print_exc(limit=4)

print("\n===== 3) Linear8bitLt forward =====")
for hw in (False, True):
    try:
        lin8 = bnb.nn.Linear8bitLt(256, 128, bias=True, has_fp16_weights=hw).to("musa")
        x8 = torch.randn(4, 256, device="musa", dtype=torch.float16)
        out8 = lin8(x8)
        # 粗参考：dequant 权重的 fp16 linear
        st8 = lin8.state
        wq = st8.CB if st8.CB is not None else lin8.weight.data
        sc = st8.SCB if st8.SCB is not None else getattr(lin8.weight, "SCB", None)
        ref8 = None
        if sc is not None:
            wdq = bnb.functional.int8_vectorwise_dequant(wq, sc).float()
            ref8 = torch.nn.functional.linear(x8.float(), wdq, lin8.bias.detach().float() if lin8.bias is not None else None)
        msg = "  has_fp16=%-5s OK ｜ out %s %s ｜ finite=%s" % (hw, tuple(out8.shape), out8.dtype, bool(torch.isfinite(out8).all()))
        if ref8 is not None:
            msg += " ｜ rel_err vs dequant fp32 %.4f" % relerr(out8, ref8)
        print(msg)
    except Exception as e:  # noqa: BLE001
        print("  has_fp16=%-5s FAIL %s: %s" % (hw, type(e).__name__, str(e)[:400]))
        traceback.print_exc(limit=5)
print("\nDONE")
