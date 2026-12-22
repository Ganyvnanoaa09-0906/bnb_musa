# -*- coding: utf-8 -*-
"""test_bnb_musa_4.py — Adam8bit vs torch AdamW 对照 + 其它优化器。"""
import sys
sys.path.insert(0, "/root/autodl-tmp")
import torch
import bnb_musa
import bitsandbytes as bnb

torch.manual_seed(0)
p = torch.nn.Parameter(torch.randn(256, 256, device="musa"))
p2 = torch.nn.Parameter(p.detach().clone())
opt = bnb.optim.Adam8bit([p], lr=1e-3)
opt2 = torch.optim.AdamW([p2], lr=1e-3, weight_decay=0.0)
grads = [torch.randn_like(p) for _ in range(5)]
for it, g in enumerate(grads):
    p.grad = g.clone()
    p2.grad = g.clone()
    opt.step()
    opt2.step()
    d = ((p.float() - p2.float()).norm() / p2.float().norm()).item()
    print("  step %d ｜ rel_diff vs torch.AdamW = %.4f" % (it + 1, d))
print("  p finite=%s" % bool(torch.isfinite(p).all()))

print("--- 其它优化器 ---")
for cls in ("Adam32bit", "Lion8bit", "AdamW8bit"):
    try:
        c = getattr(bnb.optim, cls, None)
        if c is None:
            print("  %s: not found" % cls); continue
        pp = torch.nn.Parameter(torch.randn(64, 64, device="musa"))
        o = c([pp], lr=1e-3)
        pp.grad = torch.randn_like(pp)
        o.step()
        print("  %s OK finite=%s" % (cls, bool(torch.isfinite(pp).all())))
    except Exception as e:
        print("  %s FAIL %s: %s" % (cls, type(e).__name__, str(e)[:200]))
print("DONE")
