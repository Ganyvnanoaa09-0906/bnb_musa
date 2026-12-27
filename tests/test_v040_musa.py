# -*- coding: utf-8 -*-
"""test_v040_musa.py — on-device checks for bnb_musa v0.4.0 (MTT S4000 / MUSA).

Covers the dev17 4-bit optimizer migration:
  * AdamW4bit: blocksize 64..1024 x fp32/bf16/fp16/fp64 on ``musa`` (pure-torch path)
  * native MUSA kernel (ABI bnb_musa-native-0.4.0, unsigned v map) vs pure-torch parity
  * unified bnb.optim.* optim_bits=4 for all families on ``musa`` (native + torch paths)
  * AdamW(optim_bits=4) == dedicated AdamW4bit (same kernel)
  * min_8bit_size fp32 fallback; optim_bits=8 untouched
  * native vs torch step time

Run on the MUSA machine (inside the directory that contains bnb_musa, or after pip install):
    python tests/test_v040_musa.py
Environment: BNB_MUSA_NATIVE=0 forces the pure-torch path (the script also toggles it).
"""
from __future__ import annotations

import math
import os
import sys
import time

import torch

import bnb_musa
import bitsandbytes as bnb
from bnb_musa import native
from bnb_musa.optim4bit import AdamW4bit, BLOCK_SIZES

DEV = "musa"
assert torch.musa.is_available(), "MUSA device required"


def _codes(state, n):
    b = state[:(n + 1) // 2]
    c = torch.zeros(n, dtype=torch.long, device=state.device)
    c[0::2] = (b[:(n + 1) // 2] >> 4).long()
    c[1::2] = (b[: n // 2] & 15).long()
    return c


def _codes_close(a, b):
    """#differing nibbles and max code delta between two packed states."""
    au, bu = a.to(torch.uint8), b.to(torch.uint8)
    hi = ((au >> 4) != (bu >> 4)).to(torch.int32).sum().item()
    lo = ((au & 15) != (bu & 15)).to(torch.int32).sum().item()
    dhi = ((au >> 4).to(torch.int32) - (bu >> 4).to(torch.int32)).abs().max().item()
    dlo = ((au & 15).to(torch.int32) - (bu & 15).to(torch.int32)).abs().max().item()
    return int(hi + lo), int(max(dhi, dlo))


def _state_bytes(st):
    return sum(st[k].numel() * st[k].element_size()
               for k in ("state1", "state2", "absmax1", "absmax2") if k in st)


def test_native_abi():
    st = native.status()
    print("[info] native status:", st)
    if os.environ.get("BNB_MUSA_NATIVE", "1").strip().lower() in ("0", "false", "off", "no"):
        print("[skip] BNB_MUSA_NATIVE disabled -> native tests skipped")
        return False
    assert st["loaded"], st
    assert st["abi"] == "bnb_musa-native-0.4.0", st
    assert native.optimizer_available()
    print("[PASS] native library loaded, ABI", st["abi"])
    return True


def test_adamw4bit_matrix():
    torch.manual_seed(0)
    n = 4096
    for bs in BLOCK_SIZES:
        for dt in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
            p = torch.nn.Parameter(torch.randn(n, dtype=dt, device=DEV))
            o = AdamW4bit([p], lr=1e-2, weight_decay=0.01, blocksize=bs)
            gs = [torch.randn(n, dtype=dt, device=DEV) for _ in range(3)]
            for g in gs:
                p.grad = g.clone()
                o.step()
            st = o.state[p]
            assert torch.isfinite(p).all(), (bs, dt)
            assert st["state1"].shape == (n // 2,) and st["state1"].dtype == torch.uint8
            assert st["state1"].device.type == DEV and st["absmax1"].device.type == DEV
            assert st["absmax1"].shape == ((n + bs - 1) // bs,)
            expect = 2 * (n // 2) + 2 * ((n + bs - 1) // bs) * 4
            assert o.state_bytes() == expect, (bs, dt, o.state_bytes(), expect)
    print("[PASS] AdamW4bit blocksize x dtype matrix on musa (BLOCK_SIZES x fp32/bf16/fp16/fp64)")
    # non-aligned lengths (pure-torch path)
    for n2 in (1000, 4097):
        p = torch.nn.Parameter(torch.randn(n2, device=DEV))
        o = AdamW4bit([p], lr=1e-2, blocksize=256)
        p.grad = torch.randn(n2, device=DEV); o.step()
        assert torch.isfinite(p).all()
    print("[PASS] AdamW4bit non-aligned n=1000 / 4097 on musa (torch fallback)")


def _run_adamw(use_native: bool, n=8192, steps=4, seed=1):
    """Same problem solved through dedicated AdamW4bit (fp32, blocksize 256)."""
    native.set_enabled(use_native)
    torch.manual_seed(seed)
    p0 = torch.randn(n, device=DEV)
    gs = [torch.randn(n, device=DEV) for _ in range(steps)]
    p = torch.nn.Parameter(p0.clone())
    o = AdamW4bit([p], lr=1e-2, weight_decay=0.01)
    for g in gs:
        p.grad = g.clone(); o.step()
    st = o.state[p]
    out = {"p": p.detach().clone(),
           "state": {k: st[k].clone() for k in ("state1", "state2", "absmax1", "absmax2") if k in st}}
    return out


def test_native_vs_torch():
    if not native.available():
        print("[skip] native lib not loaded")
        return
    nat = _run_adamw(True)
    tor = _run_adamw(False)
    assert torch.isfinite(nat["p"]).all()
    for k in ("state1", "state2"):
        nd, dmax = _codes_close(nat["state"][k], tor["state"][k])
        print("   %s: %d differing nibbles, max code delta %d" % (k, nd, dmax))
        assert nd <= max(2, nat["state"][k].numel() // 2000) and dmax <= 1, (k, nd, dmax)
    for k in ("absmax1", "absmax2"):
        a, b = nat["state"][k], tor["state"][k]
        rel = ((a - b).abs() / b.abs().clamp_min(1e-30)).max().item()
        print("   %s: max rel diff %.3g" % (k, rel))
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7), (k, rel)
    rel = ((nat["p"] - tor["p"]).abs() / tor["p"].abs().clamp_min(1e-30)).max().item()
    print("   p: max rel diff %.3g, max abs diff %.3g" % (rel, (nat["p"] - tor["p"]).abs().max().item()))
    assert torch.allclose(nat["p"], tor["p"], rtol=1e-5, atol=1e-5), rel
    print("[PASS] native AdamW4bit (unsigned-v kernel) ~= pure-torch path on musa")
    native.set_enabled(True)


def test_unified_families():
    n = 8192  # divisible by 256 -> native path for fp32 on musa
    half, blocks = n // 2, math.ceil(n / 256)
    cases = [
        ("Adam", lambda p: bnb.optim.Adam(p, lr=1e-2, optim_bits=4, min_8bit_size=1), True, False),
        ("AdamW", lambda p: bnb.optim.AdamW(p, lr=1e-2, weight_decay=0.01, optim_bits=4, min_8bit_size=1), True, False),
        ("LAMB", lambda p: bnb.optim.LAMB(p, lr=1e-2, optim_bits=4, min_8bit_size=1), True, False),
        ("Lion", lambda p: bnb.optim.Lion(p, lr=1e-3, optim_bits=4, min_8bit_size=1), False, False),
        ("RMSprop", lambda p: bnb.optim.RMSprop(p, lr=1e-2, optim_bits=4, min_8bit_size=1), False, False),
        ("Adagrad", lambda p: bnb.optim.Adagrad(p, lr=1e-2, optim_bits=4, min_8bit_size=1), False, False),
        ("LARS", lambda p: bnb.optim.LARS(p, lr=1e-2, momentum=0.9, optim_bits=4, min_8bit_size=1), False, False),
        ("SGD", lambda p: bnb.optim.SGD(p, lr=1e-2, momentum=0.9, optim_bits=4, min_8bit_size=1), False, False),
        ("AdEMAMix", lambda p: bnb.optim.AdEMAMix(p, lr=1e-3, optim_bits=4, min_8bit_size=1), True, True),
        ("AdEMAMix(sched)", lambda p: bnb.optim.AdEMAMix(p, lr=1e-3, optim_bits=4, min_8bit_size=1,
                                                         alpha=2.0, t_alpha=10, t_beta3=10), True, True),
    ]
    torch.manual_seed(0)
    for name, mk, two_state, ademamix in cases:
        q = torch.nn.Parameter(torch.randn(n, device=DEV))
        o = mk([q])
        for _ in range(4):
            q.grad = torch.randn(n, device=DEV)
            o.step()
        assert torch.isfinite(q).all(), name
        st = o.state[q]
        assert st["state1"].dtype == torch.uint8 and st["state1"].device.type == DEV, name
        assert st["state1"].shape == ((2 * half,) if ademamix else (half,)), name
        assert st["absmax1"].shape == ((2 * blocks,) if ademamix else (blocks,)), name
        if two_state:
            assert st["state2"].shape == (half,) and st["absmax2"].shape == (blocks,), name
        else:
            assert "state2" not in st, name
        tot = _state_bytes(st)
        print("[PASS] unified %-15s on musa, state=%s, %.3f B/param" % (name, tuple(st["state1"].shape), tot / n))
    # AdamW(optim_bits=4) == dedicated AdamW4bit on the same input (both native fp32 n%256==0)
    torch.manual_seed(7)
    p0 = torch.randn(n, device=DEV)
    gs = [torch.randn(n, device=DEV) for _ in range(4)]
    a = torch.nn.Parameter(p0.clone())
    b = torch.nn.Parameter(p0.clone())
    oa = bnb.optim.AdamW([a], lr=1e-2, weight_decay=0.01, optim_bits=4, min_8bit_size=1)
    ob = AdamW4bit([b], lr=1e-2, weight_decay=0.01)
    for g in gs:
        a.grad = g.clone(); b.grad = g.clone()
        oa.step(); ob.step()
    assert torch.equal(a, b), (a - b).abs().max().item()
    assert abs(_state_bytes(oa.state[a]) / n - 1.03125) < 1e-6
    print("[PASS] AdamW(optim_bits=4) == AdamW4bit on musa (bit-identical, 1.03125 B/param)")


def test_unified_native_vs_torch():
    if not native.available():
        print("[skip] native lib not loaded")
        return
    n = 8192
    for cls, kw, two_state, ademamix in (
        ("AdamW", {"lr": 1e-2, "weight_decay": 0.01}, True, False),
        ("Adam", {"lr": 1e-2}, True, False),
        ("SGD", {"lr": 5e-2, "momentum": 0.9}, False, False),
        ("Lion", {"lr": 1e-3}, False, False),
        ("RMSprop", {"lr": 1e-2}, False, False),
        ("Adagrad", {"lr": 1e-2}, False, False),
        ("AdEMAMix", {"lr": 1e-3}, True, True),
    ):
        outs = []
        for use_native in (True, False):
            native.set_enabled(use_native)
            torch.manual_seed(11)
            p0 = torch.randn(n, device=DEV)
            gs = [torch.randn(n, device=DEV) for _ in range(4)]
            q = torch.nn.Parameter(p0.clone())
            o = getattr(bnb.optim, cls)([q], optim_bits=4, min_8bit_size=1, **kw)
            for g in gs:
                q.grad = g.clone(); o.step()
            st = o.state[q]
            outs.append((q.detach().clone(), st["state1"].clone(), st["state2"].clone() if "state2" in st else None,
                         st["absmax1"].clone(), st["absmax2"].clone() if "absmax2" in st else None))
        (pn, s1n, s2n, a1n, a2n), (pt, s1t, s2t, a1t, a2t) = outs
        assert torch.isfinite(pn).all() and torch.isfinite(pt).all(), cls
        bad = []
        for tag, x, y in (("state1", s1n, s1t), ("state2", s2n, s2t)):
            if x is not None:
                nd, dmax = _codes_close(x, y)
                if nd > max(4, x.numel() // 1000) or dmax > 1:
                    bad.append("%s nd=%d dmax=%d" % (tag, nd, dmax))
        for tag, x, y in (("absmax1", a1n, a1t), ("absmax2", a2n, a2t)):
            if x is not None and not torch.allclose(x, y, rtol=1e-3, atol=1e-6):
                bad.append("%s maxrel=%.3g" % (tag, ((x - y).abs() / y.abs().clamp_min(1e-30)).max().item()))
        if not torch.allclose(pn, pt, rtol=1e-4, atol=1e-4):
            bad.append("p maxdiff=%.3g" % ((pn - pt).abs().max().item()))
        assert not bad, (cls, bad)
        print("[PASS] unified %-8s native ~= torch on musa (max p diff %.3g)" % (cls, (pn - pt).abs().max().item()))
    native.set_enabled(True)


def test_fallbacks_and_8bit():
    torch.manual_seed(2)
    # small param (< min_8bit_size) keeps fp32 state
    q = torch.nn.Parameter(torch.randn(64, device=DEV))
    o = bnb.optim.AdamW([q], lr=1e-2, optim_bits=4)
    q.grad = torch.randn(64, device=DEV); o.step()
    assert o.state[q]["state1"].dtype == torch.float32 and torch.isfinite(q).all()
    # bf16 unified AdamW -> pure-torch path (native kernel is fp32 only)
    q = torch.nn.Parameter(torch.randn(8192, dtype=torch.bfloat16, device=DEV))
    o = bnb.optim.AdamW([q], lr=1e-2, optim_bits=4, min_8bit_size=1)
    q.grad = torch.randn(8192, dtype=torch.bfloat16, device=DEV); o.step()
    assert o.state[q]["state1"].dtype == torch.uint8 and torch.isfinite(q).all()
    assert o.state[q]["state1"].device.type == DEV
    # n not divisible by 256 -> pure-torch path
    q = torch.nn.Parameter(torch.randn(8195, device=DEV))
    o = bnb.optim.AdamW([q], lr=1e-2, optim_bits=4, min_8bit_size=1)
    q.grad = torch.randn(8195, device=DEV); o.step()
    assert o.state[q]["state1"].dtype == torch.uint8 and torch.isfinite(q).all()
    # optim_bits=8 untouched
    q = torch.nn.Parameter(torch.randn(8192, device=DEV))
    o = bnb.optim.AdamW([q], lr=1e-2, optim_bits=8, min_8bit_size=1)
    q.grad = torch.randn(8192, device=DEV); o.step()
    assert o.state[q]["state1"].shape == (8192,) and o.state[q]["state1"].dtype == torch.uint8
    assert torch.isfinite(q).all()
    print("[PASS] min_8bit_size fallback, bf16/non-256 torch fallback, optim_bits=8 untouched on musa")


def test_speed():
    if not native.available():
        print("[skip] native lib not loaded")
        return
    n = 1 << 20  # 1M params
    res = {}
    for use_native in (True, False):
        native.set_enabled(use_native)
        torch.manual_seed(5)
        p = torch.nn.Parameter(torch.randn(n, device=DEV))
        o = AdamW4bit([p], lr=1e-3)
        g = torch.randn(n, device=DEV)
        for _ in range(3):  # warmup
            p.grad = g.clone(); o.step()
        torch.musa.synchronize()
        t0 = time.perf_counter()
        reps = 20
        for _ in range(reps):
            p.grad = g.clone(); o.step()
        torch.musa.synchronize()
        res[use_native] = (time.perf_counter() - t0) / reps * 1e3
    native.set_enabled(True)
    print("[speed] AdamW4bit n=%d: native %.3f ms/step, torch %.3f ms/step, speedup %.2fx" % (
        n, res[True], res[False], res[False] / res[True]))
    assert res[True] < res[False], "native AdamW4bit should be faster than the torch path"


def main():
    print("bnb_musa", bnb_musa.__version__, "| torch", torch.__version__, "| device", torch.musa.get_device_name(0))
    ok = test_native_abi()
    if not ok:
        native.set_enabled(False)
    test_adamw4bit_matrix()
    test_native_vs_torch()
    test_unified_families()
    test_unified_native_vs_torch()
    test_fallbacks_and_8bit()
    test_speed()
    print("=" * 70)
    print("MUSA v0.4.0 TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
