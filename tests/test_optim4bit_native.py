# -*- coding: utf-8 -*-
"""test_optim4bit_native.py — 4-bit blockwise optimizer: native MUSA kernel vs pure-torch path.

Run twice:  BNB_MUSA_NATIVE=0 python test_optim4bit_native.py   (torch baseline)
            BNB_MUSA_NATIVE=1 python test_optim4bit_native.py   (native kernels)
Checks accuracy against fp32 references and prints timings.
"""
import os
import sys
import time

sys.path.insert(0, os.environ.get("BNB_MUSA_PATH", "/root/autodl-tmp/bnb_musa_v3"))
import torch
import bnb_musa
from bnb_musa import native
from bnb_musa.optim4bit import (AdamW4bit, Lion4bit, SGD4bit, RMSprop4bit,
                                Adagrad4bit, AdEMAMix4bit, Muon4bit)

torch.manual_seed(0)
DEV = "musa"
print("mode:", "native" if native.available() else "torch", "| status:", native.status())


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def mkgrads(n, shape, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return [torch.randn(shape, generator=g).to(DEV) for _ in range(n)]


def sync():
    torch.musa.synchronize()


def timeit(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t0) / iters * 1e3


# ---------------- accuracy vs fp32 references (1024 params, 8-10 steps) ----------------
print("\n== accuracy ==")
p = torch.nn.Parameter(torch.randn(1024, device=DEV))
p2 = torch.nn.Parameter(p.detach().clone())
o1 = AdamW4bit([p], lr=1e-3, weight_decay=0.01)
o2 = torch.optim.AdamW([p2], lr=1e-3, weight_decay=0.01)
gs = mkgrads(10, (1024,), seed=11)
for g in gs:
    p.grad = g.clone(); p2.grad = g.clone(); o1.step(); o2.step()
print("  AdamW4bit vs torch.optim.AdamW (10 steps): rel_diff %.4f | state_bytes %d | dev %s" % (
    rel(p, p2), o1.state_bytes(), [str(v.device) for v in o1.state[p].values() if torch.is_tensor(v)][:2]))


def lion_ref(p0, grads, lr, b1, b2, wd):
    q = p0.clone(); m = torch.zeros_like(q)
    for g in grads:
        upd = m * b1 + (1 - b1) * g
        if wd > 0: q = q * (1 - lr * wd)
        q = q - lr * torch.sign(upd)
        m = m * b2 + (1 - b2) * g
    return q


def sgd_ref(p0, grads, lr, mu, wd):
    q = p0.clone(); m = torch.zeros_like(q)
    for i, g in enumerate(grads):
        gv = g.clone()
        if wd > 0: gv = gv + q * wd
        m = gv if i == 0 else m * mu + gv
        q = q - lr * m
    return q


def rms_ref(p0, grads, lr, alpha, eps, wd):
    q = p0.clone(); s = torch.zeros_like(q)
    for g in grads:
        gv = g.clone()
        if wd > 0: gv = gv + q * wd
        s = s * alpha + (1 - alpha) * gv * gv
        q = q - lr * g / (torch.sqrt(s) + eps)
    return q


def adagrad_ref(p0, grads, lr, eps, wd):
    q = p0.clone(); s = torch.zeros_like(q)
    for g in grads:
        gv = g.clone()
        if wd > 0: gv = gv + q * wd
        s = s + gv * gv
        q = q - lr * g / (torch.sqrt(s) + eps)
    return q


def ademamix_ref(p0, grads, lr, b1, b2, b3, alpha, eps, wd):
    q = p0.clone(); s1 = torch.zeros_like(q); s2 = torch.zeros_like(q); s3 = torch.zeros_like(q)
    for i, g in enumerate(grads):
        st = i + 1
        s2 = s2 * b2 + (1 - b2) * g * g
        s1 = s1 * b1 + (1 - b1) * g
        s3 = s3 * b3 + (1 - b3) * g
        c1 = 1 - b1 ** st; c2 = (1 - b2 ** st) ** 0.5
        pn = q - lr * ((s1 / c1 + alpha * s3) / (torch.sqrt(s2) / c2 + eps))
        if wd > 0: pn = pn * (1 - lr * wd)
        q = pn
    return q


for name, cls, kw, ref in (
        ("Lion4bit", Lion4bit, dict(lr=1e-4, weight_decay=0.01), lambda p0, g: lion_ref(p0, g, 1e-4, 0.9, 0.99, 0.01)),
        ("SGD4bit", SGD4bit, dict(lr=1e-3, momentum=0.9, weight_decay=0.01), lambda p0, g: sgd_ref(p0, g, 1e-3, 0.9, 0.01)),
        ("RMSprop4bit", RMSprop4bit, dict(lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0.01), lambda p0, g: rms_ref(p0, g, 1e-2, 0.99, 1e-8, 0.01)),
        ("Adagrad4bit", Adagrad4bit, dict(lr=1e-2, eps=1e-10, weight_decay=0.01), lambda p0, g: adagrad_ref(p0, g, 1e-2, 1e-10, 0.01)),
        ("AdEMAMix4bit", AdEMAMix4bit, dict(lr=1e-3), lambda p0, g: ademamix_ref(p0, g, 1e-3, 0.9, 0.999, 0.9999, 5.0, 1e-8, 1e-2)),
):
    pa = torch.nn.Parameter(torch.randn(1024, device=DEV)); p0 = pa.detach().clone()
    oa = cls([pa], **kw)
    gg = mkgrads(8, (1024,), seed=31)
    for g in gg:
        pa.grad = g.clone(); oa.step()
    print("  %-14s rel_diff %.4f | state_bytes %d" % (name, rel(pa, ref(p0, gg)), oa.state_bytes()))

# ---------------- timing: 262144 params (256 * 1024), 5 steps ----------------
print("\n== timings (n=262144, 5 steps, ms/step) ==")
N = 262144
for name, cls, kw in (("AdamW4bit", AdamW4bit, dict(lr=1e-3, weight_decay=0.01)),
                      ("Lion4bit", Lion4bit, dict(lr=1e-4, weight_decay=0.01)),
                      ("AdEMAMix4bit", AdEMAMix4bit, dict(lr=1e-3))):
    pp = torch.nn.Parameter(torch.randn(N, device=DEV))
    gg = mkgrads(5, (N,), seed=77)
    oo = cls([pp], **kw)
    def one(g):
        pp.grad = g
        oo.step()
    ms = timeit(lambda: one(gg[0]), warmup=2, iters=5)
    print("  %-14s %.3f ms/step" % (name, ms))

# correctness of native state after many steps: state_bytes stays constant
pbig = torch.nn.Parameter(torch.randn(N, device=DEV))
ob = AdamW4bit([pbig], lr=1e-3)
for i in range(5):
    pbig.grad = mkgrads(1, (N,), seed=100 + i)[0]
    ob.step()
print("\n  AdamW4bit(262144) state_bytes=%d (%.3f B/param) finite=%s" % (ob.state_bytes(), ob.state_bytes() / N, bool(torch.isfinite(pbig).all())))
print("DONE")
