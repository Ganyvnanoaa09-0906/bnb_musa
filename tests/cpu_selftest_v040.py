# -*- coding: utf-8 -*-
"""cpu_selftest_v040.py — CPU self-test for bnb_musa's 4-bit optimizer port (no MUSA needed).

Runs the pure-torch implementation on CPU tensors: the installed bitsandbytes (0.50.2 /
dev13) + the bnb_musa runtime patch (unified.install) + the dedicated classes.  This is
the companion of cpu_parity_v040.py (which compares against the real bnb-cpu dev17 native
kernels): here we check layouts, sizes, fallbacks, skip_zeros, non-finite grads and that
optim_bits=8/32 are untouched.

    py -3.11 tests/cpu_selftest_v040.py
"""
from __future__ import annotations

import importlib
import math
import os
import sys
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))


def _load_musa_optim4bit():
    pkg = types.ModuleType("bnb_musa")
    pkg.__path__ = [os.path.join(ROOT, "bnb_musa")]
    sys.modules["bnb_musa"] = pkg
    native = importlib.import_module("bnb_musa.native")      # no .so on CPU -> available() False
    setattr(sys.modules["bnb_musa"], "native", native)
    return importlib.import_module("bnb_musa.optim4bit")


mod4bit = _load_musa_optim4bit()
unified = mod4bit.unified
try:  # on a MUSA box, bitsandbytes needs torchada's alias patch even for CPU tensors
    import torchada  # noqa: F401
except Exception:  # noqa: BLE001
    pass
import bitsandbytes as bnb  # noqa: E402

assert unified.install(), "unified.install() failed: %r" % (unified.INSTALL_INFO,)


def _step(opt, p, grads):
    for g in grads:
        p.grad = g.clone()
        opt.step()


def _state_bytes(st):
    return sum(st[k].numel() * st[k].element_size()
               for k in ("state1", "state2", "absmax1", "absmax2") if k in st)


# --------------------------------------------------------------------------- #
def test_adamw4bit_blocksize_dtype_matrix():
    torch.manual_seed(0)
    n = 4096
    for bs in mod4bit.BLOCK_SIZES:
        for dt in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
            p0 = torch.randn(n).to(dt)
            p = torch.nn.Parameter(p0.clone())
            opt = mod4bit.AdamW4bit([p], lr=1e-2, weight_decay=0.01, blocksize=bs)
            gs = [torch.randn(n).to(dt) for _ in range(3)]
            _step(opt, p, gs)
            st = opt.state[p]
            assert torch.isfinite(p).all(), (bs, dt)
            assert st["state1"].shape == (n // 2,) and st["state1"].dtype == torch.uint8
            assert st["absmax1"].shape == ((n + bs - 1) // bs,) and st["absmax1"].dtype == torch.float32
            assert st["state1"].device.type == "cpu"
            # every tensor of the state stays on the param's device
            assert all(v.device == p.device for v in st.values() if torch.is_tensor(v))
            expect = 2 * (n // 2) + 2 * ((n + bs - 1) // bs) * 4
            assert opt.state_bytes() == expect, (bs, dt, opt.state_bytes(), expect)
    # default blocksize 256: ~1.03 B/param
    p = torch.nn.Parameter(torch.randn(n))
    o = mod4bit.AdamW4bit([p])
    p.grad = torch.randn(n); o.step()
    assert abs(o.state_bytes() / n - 1.03125) < 1e-6, o.state_bytes() / n
    # invalid blocksize is rejected
    try:
        mod4bit.AdamW4bit([torch.nn.Parameter(torch.randn(64))], blocksize=100)
        raise AssertionError("blocksize=100 should raise")
    except ValueError:
        pass
    # non-aligned / odd lengths with every blocksize
    for bs in mod4bit.BLOCK_SIZES:
        for n2 in (300, 1000, 4097):
            p = torch.nn.Parameter(torch.randn(n2))
            o = mod4bit.AdamW4bit([p], lr=1e-2, blocksize=bs)
            _step(o, p, [torch.randn(n2) for _ in range(2)])
            assert torch.isfinite(p).all() and o.state[p]["absmax1"].numel() == (n2 + bs - 1) // bs
    print("[PASS] AdamW4bit blocksize x dtype matrix (n=4096; non-aligned 300/1000/4097)")


def test_unified_all_families():
    n = 8195  # odd: tail block + odd nibble
    half = (n + 1) // 2
    blocks = math.ceil(n / 256)
    cases = [
        ("Adam", lambda p: bnb.optim.Adam(p, lr=1e-2, optim_bits=4, min_8bit_size=1), True, False),
        ("AdamW", lambda p: bnb.optim.AdamW(p, lr=1e-2, optim_bits=4, min_8bit_size=1), True, False),
        ("LAMB", lambda p: bnb.optim.LAMB(p, lr=1e-2, optim_bits=4, min_8bit_size=1), True, False),
        ("Lion", lambda p: bnb.optim.Lion(p, lr=1e-2, optim_bits=4, min_8bit_size=1), False, False),
        ("RMSprop", lambda p: bnb.optim.RMSprop(p, lr=1e-2, optim_bits=4, min_8bit_size=1), False, False),
        ("Adagrad", lambda p: bnb.optim.Adagrad(p, lr=1e-2, optim_bits=4, min_8bit_size=1), False, False),
        ("LARS", lambda p: bnb.optim.LARS(p, lr=1e-2, momentum=0.9, optim_bits=4, min_8bit_size=1), False, False),
        ("SGD", lambda p: bnb.optim.SGD(p, lr=1e-2, momentum=0.9, optim_bits=4, min_8bit_size=1), False, False),
        ("AdEMAMix", lambda p: bnb.optim.AdEMAMix(p, lr=1e-2, optim_bits=4, min_8bit_size=1), True, True),
        ("AdEMAMix(sched)",
         lambda p: bnb.optim.AdEMAMix(p, lr=1e-2, optim_bits=4, min_8bit_size=1, alpha=2.0, t_alpha=10, t_beta3=10),
         True, True),
    ]
    torch.manual_seed(0)
    for name, mk, two_state, ademamix in cases:
        q = torch.nn.Parameter(torch.randn(n))
        o = mk([q])
        _step(o, q, [torch.randn(n) for _ in range(3)])
        assert torch.isfinite(q).all(), name
        st = o.state[q]
        assert st["state1"].dtype == torch.uint8, name
        assert st["state1"].shape == ((2 * half,) if ademamix else (half,)), (name, st["state1"].shape)
        assert st["absmax1"].shape == ((2 * blocks,) if ademamix else (blocks,)), (name, st["absmax1"].shape)
        if two_state:
            assert st["state2"].shape == (half,) and st["absmax2"].shape == (blocks,), name
        else:
            assert "state2" not in st, name
        assert st["qmap2"].numel() == 256 if ademamix or two_state else True
        print("[PASS] unified %-15s n=%d state1=%s" % (name, n, tuple(st["state1"].shape)))
    # AdamW(optim_bits=4) == dedicated AdamW4bit (same pure-torch kernel)
    n2 = 8192
    torch.manual_seed(1)
    a = torch.nn.Parameter(torch.randn(n2))
    b = torch.nn.Parameter(a.detach().clone())
    oa = bnb.optim.AdamW([a], lr=1e-2, weight_decay=0.01, optim_bits=4, min_8bit_size=1)
    ob = mod4bit.AdamW4bit([b], lr=1e-2, weight_decay=0.01)
    for _ in range(4):
        g = torch.randn(n2)
        a.grad = g.clone(); b.grad = g.clone()
        oa.step(); ob.step()
    assert torch.equal(a, b), (a - b).abs().max().item()
    st = oa.state[a]
    tot = _state_bytes(st)
    assert abs(tot / n2 - 1.03125) < 1e-6, tot / n2
    print("[PASS] AdamW(optim_bits=4) == AdamW4bit (%.5f B/param)" % (tot / n2))


def test_small_param_fallback_and_8bit_untouched():
    torch.manual_seed(2)
    # small param (< min_8bit_size) keeps fp32 state
    q = torch.nn.Parameter(torch.randn(64))
    o = bnb.optim.AdamW([q], lr=1e-2, optim_bits=4)
    q.grad = torch.randn(64); o.step()
    assert o.state[q]["state1"].dtype == torch.float32
    assert torch.isfinite(q).all()
    # optim_bits=8 unchanged (uint8 state of size n, dynamic qmap)
    q = torch.nn.Parameter(torch.randn(8192))
    o = bnb.optim.AdamW([q], lr=1e-2, optim_bits=8, min_8bit_size=1)
    q.grad = torch.randn(8192); o.step()
    assert o.state[q]["state1"].shape == (8192,) and o.state[q]["state1"].dtype == torch.uint8
    assert o.state[q]["qmap1"].numel() == 256
    assert not torch.equal(o.state[q]["qmap1"], mod4bit.make_qmap_signed())  # dynamic map, not the 4-bit table
    assert torch.isfinite(q).all()
    # optim_bits=32 unchanged (fp32 state)
    q = torch.nn.Parameter(torch.randn(8192))
    o = bnb.optim.AdamW([q], lr=1e-2, optim_bits=32, min_8bit_size=1)
    q.grad = torch.randn(8192); o.step()
    assert o.state[q]["state1"].dtype == torch.float32 and torch.isfinite(q).all()
    print("[PASS] min_8bit_size fp32 fallback; optim_bits=8 / 32 untouched")


def test_skip_zeros():
    torch.manual_seed(3)
    n = 4096
    MockArgs = bnb.optim.optimizer.MockArgs

    def _args4():
        return MockArgs({"optim_bits": 4, "min_8bit_size": 1, "max_unorm": 0.0, "skip_zeros": True})

    for name, mk in (("SGD", lambda p: bnb.optim.SGD(p, lr=1e-2, momentum=0.9, args=_args4())),
                     ("Lion", lambda p: bnb.optim.Lion(p, lr=1e-3, args=_args4()))):
        p0 = torch.randn(n)
        q = torch.nn.Parameter(p0.clone())
        o = mk([q])
        g = torch.randn(n)
        g[n // 2:] = 0.0
        q.grad = g.clone(); o.step()
        # zero-grad elements must be untouched (exactly)
        assert torch.equal(q.detach()[n // 2:], p0[n // 2:]), name
        codes = o.state[q]["state1"].clone()
        q.grad = g.clone(); o.step()
        # the zero-grad half keeps its state (stable: all-zero blocks store code 8)
        assert torch.equal(o.state[q]["state1"], codes), name
        assert not torch.equal(q.detach()[: n // 2], p0[: n // 2]), name
        print("[PASS] %s skip_zeros: zero-grad elements untouched" % name)
    # two-state (Adam) ignores skip_zeros like the C kernel (all elements update)
    q = torch.nn.Parameter(torch.ones(4096))
    o = bnb.optim.Adam([q], lr=1e-2, args=_args4())
    g = torch.zeros(4096); g[:2048] = 1.0
    q.grad = g.clone(); o.step()
    assert (q.detach()[2048:] == 1.0).all()  # zero grad -> no movement here anyway
    assert o.state[q]["state2"].any()         # state is updated for every element (2-state ignores skip_zeros)
    print("[PASS] Adam(2-state) skip_zeros matches kernel (2-state path ignores it)")


def test_nonfinite_grads_two_state():
    torch.manual_seed(4)
    n = 4096
    q = torch.nn.Parameter(torch.randn(n))
    o = bnb.optim.AdamW([q], lr=1e-2, optim_bits=4, min_8bit_size=1)
    g = torch.randn(n)
    q.grad = g.clone(); o.step()
    before = q.detach().clone()
    g2 = torch.randn(n); g2[100] = float("nan"); g2[300] = float("inf")
    q.grad = g2.clone(); o.step()
    assert torch.equal(q.detach()[100], before[100]) and torch.equal(q.detach()[300], before[300])
    assert torch.isfinite(q).all()
    # the non-finite lanes are stored as the zero code (8) of the symmetric map
    # (a block with other non-zero lanes decodes code 8 as +absmax/15, exactly like the C kernel)
    st = o.state[q]
    def codes_of(state, n):
        b = state[:(n + 1) // 2]
        c = torch.zeros(n, dtype=torch.long)
        c[0::2] = (b[:(n + 1) // 2] >> 4).long()
        c[1::2] = (b[: n // 2] & 15).long()
        return c
    c1 = codes_of(st["state1"], n)
    assert int(c1[100]) == 8 and int(c1[300]) == 8, (int(c1[100]), int(c1[300]))
    print("[PASS] non-finite grads (2-state): p kept, those state lanes zeroed")


def test_install_idempotent_uninstall():
    assert unified.install() is True and unified.install() is True
    assert unified.uninstall() is True
    q = torch.nn.Parameter(torch.randn(8192))
    o = bnb.optim.AdamW([q], lr=1e-2, optim_bits=4, min_8bit_size=1)
    raised = False
    try:
        q.grad = torch.randn(8192); o.step()
    except NotImplementedError:
        raised = True
    assert raised, "stock bitsandbytes should reject optim_bits=4 after uninstall()"
    assert unified.install() is True
    q = torch.nn.Parameter(torch.randn(8192))
    o = bnb.optim.AdamW([q], lr=1e-2, optim_bits=4, min_8bit_size=1)
    q.grad = torch.randn(8192); o.step()
    assert o.state[q]["state1"].dtype == torch.uint8
    print("[PASS] install() idempotent; uninstall() restores stock (raises NotImplementedError); re-install works")


def main():
    test_adamw4bit_blocksize_dtype_matrix()
    test_unified_all_families()
    test_small_param_fallback_and_8bit_untouched()
    test_skip_zeros()
    test_nonfinite_grads_two_state()
    test_install_idempotent_uninstall()
    print("=" * 70)
    print("CPU SELFTEST v0.4.0 PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
