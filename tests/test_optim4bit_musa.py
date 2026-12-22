# -*- coding: utf-8 -*-
"""test_optim4bit_musa.py — MUSA 上 4-bit 优化器家族：多步 vs fp32 参考 + state_bytes。"""
import sys
sys.path.insert(0, "/root/autodl-tmp/bnb_musa_v2")
import torch
import bnb_musa
from bnb_musa.optim4bit import (AdamW4bit, Lion4bit, SGD4bit, RMSprop4bit,
                                Adagrad4bit, AdEMAMix4bit, Muon4bit,
                                zeropower_via_newtonschulz5)

torch.manual_seed(0)
DEV = "musa"
print("bnb_musa", bnb_musa.__version__, "| optim4bit OK, device:", torch.zeros(1, device=DEV).device)


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def mkgrads(n_grads, shape, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for _ in range(n_grads):
        t = torch.randn(shape, generator=g).to(DEV)
        out.append(t)
    return out


def state_devices(opt):
    devs = set()
    for st in opt.state.values():
        for v in st.values():
            if torch.is_tensor(v):
                devs.add(str(v.device))
    return sorted(devs)


# ============================ AdamW4bit ============================
print("\n===== 1) AdamW4bit vs torch.optim.AdamW（10 步）=====")
p = torch.nn.Parameter(torch.randn(1024, device=DEV))
p2 = torch.nn.Parameter(p.detach().clone())
opt = AdamW4bit([p], lr=1e-3, weight_decay=0.01)
opt2 = torch.optim.AdamW([p2], lr=1e-3, weight_decay=0.01)
grads = mkgrads(10, (1024,), seed=11)
for i, g in enumerate(grads):
    p.grad = g.clone(); p2.grad = g.clone()
    opt.step(); opt2.step()
    if i in (0, 1, 4, 9):
        print("  step %2d rel_diff %.4f" % (i + 1, rel(p, p2)))
sb = opt.state_bytes()
fp32_state = 8 * p.numel()
print("  state_bytes=%d（%.3f B/param）| fp32 AdamW state=%d（8 B/param）| 节省 %.2fx | state device %s" % (sb, sb / p.numel(), fp32_state, fp32_state / sb, state_devices(opt)))

# 非 256 整数倍：300 参数（2 blocks, pad 212）
p300 = torch.nn.Parameter(torch.randn(300, device=DEV))
opt300 = AdamW4bit([p300], lr=1e-3)
g300 = mkgrads(3, (300,), seed=12)
for g in g300:
    p300.grad = g.clone(); opt300.step()
print("  non-multiple n=300: finite=%s state_bytes=%d (%.3f B/param)" % (bool(torch.isfinite(p300).all()), opt300.state_bytes(), opt300.state_bytes() / 300))

# ============================ Lion4bit ============================
print("\n===== 2) Lion4bit vs fp32 Lion 参考 =====")
def lion_ref(p0, grads, lr, b1, b2, wd=0.0):
    p = p0.clone(); m = torch.zeros_like(p)
    for g in grads:
        upd = m * b1 + (1 - b1) * g
        if wd > 0: p = p * (1 - lr * wd)
        p = p - lr * torch.sign(upd)
        m = m * b2 + (1 - b2) * g
    return p

pA = torch.nn.Parameter(torch.randn(1024, device=DEV)); p0 = pA.detach().clone()
optA = Lion4bit([pA], lr=1e-4, weight_decay=0.01)
grads = mkgrads(8, (1024,), seed=21)
for g in grads:
    pA.grad = g.clone(); optA.step()
ref = lion_ref(p0, grads, 1e-4, 0.9, 0.99, 0.01)
print("  Lion4bit rel_diff %.4f | state %.3f B/param | device %s | finite %s" % (rel(pA, ref), optA.state_bytes() / pA.numel(), state_devices(optA), bool(torch.isfinite(pA).all())))

# ============================ SGD4bit ============================
print("\n===== 3) SGD4bit（momentum）vs fp32 参考 =====")
def sgd_ref(p0, grads, lr, mu, wd=0.0):
    p = p0.clone(); m = torch.zeros_like(p)
    for i, g in enumerate(grads):
        gv = g.clone()
        if wd > 0: gv = gv + p * wd
        m = gv if i == 0 else m * mu + gv
        p = p - lr * m
    return p

pA = torch.nn.Parameter(torch.randn(1024, device=DEV)); p0 = pA.detach().clone()
optA = SGD4bit([pA], lr=1e-3, momentum=0.9, weight_decay=0.01)
grads = mkgrads(8, (1024,), seed=31)
for g in grads:
    pA.grad = g.clone(); optA.step()
ref = sgd_ref(p0, grads, 1e-3, 0.9, 0.01)
print("  SGD4bit rel_diff %.4f | state %.3f B/param | device %s | finite %s" % (rel(pA, ref), optA.state_bytes() / pA.numel(), state_devices(optA), bool(torch.isfinite(pA).all())))

# ============================ RMSprop4bit ============================
print("\n===== 4) RMSprop4bit vs fp32 参考 =====")
def rms_ref(p0, grads, lr, alpha, eps, wd=0.0):
    p = p0.clone(); s = torch.zeros_like(p)
    for g in grads:
        gv = g.clone()
        if wd > 0: gv = gv + p * wd
        s = s * alpha + (1 - alpha) * gv * gv
        p = p - lr * g / (torch.sqrt(s) + eps)
    return p

pA = torch.nn.Parameter(torch.randn(1024, device=DEV)); p0 = pA.detach().clone()
optA = RMSprop4bit([pA], lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0.01)
grads = mkgrads(8, (1024,), seed=41)
for g in grads:
    pA.grad = g.clone(); optA.step()
ref = rms_ref(p0, grads, 1e-2, 0.99, 1e-8, 0.01)
print("  RMSprop4bit rel_diff %.4f | state %.3f B/param | device %s | finite %s" % (rel(pA, ref), optA.state_bytes() / pA.numel(), state_devices(optA), bool(torch.isfinite(pA).all())))

# ============================ Adagrad4bit ============================
print("\n===== 5) Adagrad4bit vs fp32 参考 =====")
def adagrad_ref(p0, grads, lr, eps, wd=0.0):
    p = p0.clone(); s = torch.zeros_like(p)
    for g in grads:
        gv = g.clone()
        if wd > 0: gv = gv + p * wd
        s = s + gv * gv
        p = p - lr * g / (torch.sqrt(s) + eps)
    return p

pA = torch.nn.Parameter(torch.randn(1024, device=DEV)); p0 = pA.detach().clone()
optA = Adagrad4bit([pA], lr=1e-2, eps=1e-10, weight_decay=0.01)
grads = mkgrads(8, (1024,), seed=51)
for g in grads:
    pA.grad = g.clone(); optA.step()
ref = adagrad_ref(p0, grads, 1e-2, 1e-10, 0.01)
print("  Adagrad4bit rel_diff %.4f | state %.3f B/param | device %s | finite %s" % (rel(pA, ref), optA.state_bytes() / pA.numel(), state_devices(optA), bool(torch.isfinite(pA).all())))

# ============================ AdEMAMix4bit ============================
print("\n===== 6) AdEMAMix4bit vs fp32 参考 =====")
def ademamix_ref(p0, grads, lr, b1, b2, b3, alpha, eps, wd=0.0):
    p = p0.clone(); s1 = torch.zeros_like(p); s2 = torch.zeros_like(p); s3 = torch.zeros_like(p)
    for i, g in enumerate(grads):
        st = i + 1
        s2 = s2 * b2 + (1 - b2) * g * g
        s1 = s1 * b1 + (1 - b1) * g
        s3 = s3 * b3 + (1 - b3) * g
        c1 = 1 - b1 ** st; c2 = (1 - b2 ** st) ** 0.5
        pn = p - lr * ((s1 / c1 + alpha * s3) / (torch.sqrt(s2) / c2 + eps))
        if wd > 0: pn = pn * (1 - lr * wd)
        p = pn
    return p

pA = torch.nn.Parameter(torch.randn(1024, device=DEV)); p0 = pA.detach().clone()
optA = AdEMAMix4bit([pA], lr=1e-3)
grads = mkgrads(8, (1024,), seed=61)
for g in grads:
    pA.grad = g.clone(); optA.step()
ref = ademamix_ref(p0, grads, 1e-3, 0.9, 0.999, 0.9999, 5.0, 1e-8, 1e-2)
print("  AdEMAMix4bit rel_diff %.4f | state %.3f B/param | device %s | finite %s" % (rel(pA, ref), optA.state_bytes() / pA.numel(), state_devices(optA), bool(torch.isfinite(pA).all())))

# ============================ Muon4bit ============================
print("\n===== 7) Muon4bit vs fp32 Muon 参考（2D 矩阵 + 1D 向量）=====")
def muon_ref(p0, grads, lr, momentum, ns_iters=5, wd=0.0):
    p = p0.clone(); buf = torch.zeros_like(p)
    for g in grads:
        buf = buf * momentum + g
        d = g + buf * momentum
        if d.ndim == 2:
            d = zeropower_via_newtonschulz5(d, ns_iters)
            d = d * max(1.0, d.size(0) / d.size(1)) ** 0.5
        if wd > 0: p = p * (1 - lr * wd)
        p = p - lr * d
    return p

torch.manual_seed(5)
pM = torch.nn.Parameter(torch.randn(32, 48, device=DEV)); p0 = pM.detach().clone()
optM = Muon4bit([pM], lr=0.02, momentum=0.95, ns_iters=5)
gm = mkgrads(6, (32, 48), seed=71)
for g in gm:
    pM.grad = g.clone(); optM.step()
ref = muon_ref(p0, gm, 0.02, 0.95, 5)
print("  Muon4bit(2D 32x48) rel_diff %.4f | state %.3f B/param | device %s | finite %s" % (rel(pM, ref), optM.state_bytes() / pM.numel(), state_devices(optM), bool(torch.isfinite(pM).all())))
pV = torch.nn.Parameter(torch.randn(512, device=DEV)); optV = Muon4bit([pV], lr=0.02)
gv = mkgrads(4, (512,), seed=72)
for g in gv:
    pV.grad = g.clone(); optV.step()
print("  Muon4bit(1D 512) finite=%s | state %.3f B/param" % (bool(torch.isfinite(pV).all()), optV.state_bytes() / pV.numel()))

print("\n===== 8) 内存对照 =====")
n = 1024
print("  AdamW4bit %.2f B/param vs fp32 AdamW 8 B/param → %.2fx less" % (sb / n, (8 * n) / sb))
print("  Lion/SGD4bit/RMSprop4bit/Adagrad4bit (1024 params): 528 B → 0.516 B/param vs fp32 1-state 4 B/param → 7.75x less")
print("  Muon4bit: 0.516 B/param vs fp32 momentum 4 B/param → 7.75x less")
print("  AdEMAMix4bit: %.2f B/param" % (optA.state_bytes() / n))
print("\nDONE")
