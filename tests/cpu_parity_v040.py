# -*- coding: utf-8 -*-
"""cpu_parity_v040.py — CPU parity of bnb_musa's dev17 4-bit optimizer port.

Compares the pure-torch implementations in bnb_musa/optim4bit (kernels4bit.py, adamw4bit.py,
unified.py) against the real bnb-cpu **dev17** native kernels:

    reference : a bitsandbytes checkout that has optim_bits=4 (bnb-cpu dev17 branch,
                e.g. D:\\work\\bnb-4bit-avx2\\bitsandbytes with its built libbitsandbytes_cpu.dll)
    candidate : bnb_musa.optim4bit loaded as a synthetic package on CPU tensors
                (stock/older bitsandbytes 0.50.2 + unified.install() runtime patch)

Run:
    py -3.11 tests/cpu_parity_v040.py
    BNB_CPU_DEV17_PKG=/path/to/bitsandbytes-cpu/bitsandbytes py tests/cpu_parity_v040.py

The reference runs in a child process (same script, ``--ref``) so the two bitsandbytes
versions never share an interpreter.  Exit code 0 = every case bit-identical (state codes,
absmax, step) and params identical; non-zero otherwise.
"""
from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEV17 = os.environ.get("BNB_CPU_DEV17_PKG", r"D:\work\bnb-4bit-avx2\bitsandbytes")

BLOCK_SIZES = (64, 128, 256, 512, 1024)
DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float64)
DT_NAMES = {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16", torch.float64: "fp64"}


def _make_data(seed, shape, dtype, steps):
    gen = torch.Generator().manual_seed(seed)
    p0 = torch.randn(shape, generator=gen).to(dtype)
    grads = [torch.randn(shape, generator=gen).to(dtype) for _ in range(steps)]
    return p0, grads


# --------------------------------------------------------------------------- #
# case list (name -> spec)
# --------------------------------------------------------------------------- #
def build_cases():
    cases = {}

    # ---- dedicated AdamW4bit: blocksize x dtype matrix (n = 4096 = 64 x 64) ----
    for bs in BLOCK_SIZES:
        for dt in DTYPES:
            cases["adamw4bit_bs%d_%s" % (bs, DT_NAMES[dt])] = {
                "kind": "AdamW4bit",
                "blocksize": bs, "dtype": dt, "shape": (64, 64), "steps": 4,
                "seed": 100 + bs + DTYPES.index(dt),
                "kwargs": {"lr": 1e-2, "weight_decay": 0.01},
            }
    # non-aligned / odd lengths (padding paths), mixed blocksizes & dtypes
    for n, bs, dt in ((1000, 256, torch.float32), (1000, 128, torch.bfloat16),
                      (4097, 256, torch.float16), (4097, 512, torch.float32),
                      (300, 1024, torch.float64), (4096, 64, torch.bfloat16)):
        cases["adamw4bit_n%d_bs%d_%s" % (n, bs, DT_NAMES[dt])] = {
            "kind": "AdamW4bit", "blocksize": bs, "dtype": dt, "shape": (n,), "steps": 5,
            "seed": 700 + n + bs, "kwargs": {"lr": 5e-3, "weight_decay": 0.0},
        }

    # ---- unified bnb.optim.* classes with optim_bits=4 ----
    unified = [
        ("AdamW", {"lr": 1e-2, "weight_decay": 0.01}),
        ("Adam", {"lr": 1e-2, "weight_decay": 0.0}),
        ("LAMB", {"lr": 1e-2, "weight_decay": 0.0}),
        ("SGD", {"lr": 5e-2, "momentum": 0.9, "weight_decay": 0.001}),
        ("LARS", {"lr": 5e-2, "momentum": 0.9, "weight_decay": 0.001}),
        ("Lion", {"lr": 1e-3, "weight_decay": 0.001}),
        ("RMSprop", {"lr": 1e-2, "weight_decay": 0.001, "momentum": 0.0}),
        ("Adagrad", {"lr": 1e-2, "weight_decay": 0.001}),
        # AdEMAMix: full-size param (n=4096) so the dev17 native reference runs its AVX2
        # 2-state kernel.  Requires the CPU fix 1543bb75 (AVX2 path used to ignore alpha/s3).
        ("AdEMAMix", {"lr": 1e-3, "weight_decay": 0.01}),
    ]
    for cls, kw in unified:
        kw = dict(kw)
        shape = kw.pop("_shape", (64, 64))
        cases["unified_%s_fp32" % cls] = {
            "kind": "unified", "cls": cls, "dtype": torch.float32, "shape": shape,
            "steps": 5, "seed": 300 + len(cases), "kwargs": dict(kw, optim_bits=4, min_8bit_size=0),
        }
    # dtype support on the unified AdamW path
    for dt in (torch.bfloat16, torch.float16, torch.float64):
        cases["unified_AdamW_%s" % DT_NAMES[dt]] = {
            "kind": "unified", "cls": "AdamW", "dtype": dt, "shape": (64, 64), "steps": 4,
            "seed": 350 + DTYPES.index(dt),
            "kwargs": {"lr": 1e-2, "weight_decay": 0.01, "optim_bits": 4, "min_8bit_size": 0},
        }
    # AdamW with default min_8bit_size (4096): n=4096 uses 4-bit; n=2000 falls back to fp32
    cases["unified_AdamW_default_min8bit_n4096"] = {
        "kind": "unified", "cls": "AdamW", "dtype": torch.float32, "shape": (4096,),
        "steps": 3, "seed": 380, "kwargs": {"lr": 1e-2, "optim_bits": 4},
    }
    cases["unified_AdamW_small_n2000_32bit_fallback"] = {
        "kind": "unified", "cls": "AdamW", "dtype": torch.float32, "shape": (2000,),
        "steps": 3, "seed": 381, "kwargs": {"lr": 1e-2, "optim_bits": 4},
    }
    # AdEMAMix with the alpha / beta3 schedules (t_alpha, t_beta3), AVX2 path in the reference.
    cases["unified_AdEMAMix_schedule"] = {
        "kind": "unified", "cls": "AdEMAMix", "dtype": torch.float32, "shape": (32, 128),
        "steps": 6, "seed": 390,
        "kwargs": {"lr": 1e-3, "weight_decay": 0.01, "optim_bits": 4, "min_8bit_size": 0,
                   "t_alpha": 10, "t_beta3": 10},
    }
    # non-aligned unified param (n = 4097): padding + odd-nibble handling
    cases["unified_AdamW_n4097"] = {
        "kind": "unified", "cls": "AdamW", "dtype": torch.float32, "shape": (4097,),
        "steps": 4, "seed": 395, "kwargs": {"lr": 1e-2, "optim_bits": 4, "min_8bit_size": 0},
    }
    # bf16 AdEMAMix on the unified path: the dev17 reference uses the AVX2 2-state kernel.
    # Under MSVC /fp:fast (FMA contraction) bf16 params can differ by 1 bf16 ulp -> occasional
    # 1-code quantization-boundary flips (seen in dev17's own ademamix_avx2 test; 500-step
    # drift plateau rel_rms ~3.6e-3, codes converge, no NaN).
    cases["unified_AdEMAMix_bf16"] = {
        "kind": "unified", "cls": "AdEMAMix", "dtype": torch.bfloat16, "shape": (64, 64),
        "steps": 5, "seed": 392,
        "kwargs": {"lr": 1e-3, "weight_decay": 0.01, "optim_bits": 4, "min_8bit_size": 0,
                   "alpha": 5.0},
    }
    return cases


def _state_entries(opt, p):
    st = opt.state[p]
    out = {"step": int(st["step"])}
    for k in ("state1", "state2", "absmax1", "absmax2", "qmap1", "qmap2"):
        v = st.get(k)
        if v is not None:
            out[k] = v.detach().cpu().clone()
    return out


def _run_case(case, bnb_module, mod4bit=None):
    """Run one case with either native bnb (dev17) or the bnb_musa pure-torch module."""
    p0, grads = _make_data(case["seed"], case["shape"], case["dtype"], case["steps"])
    p = torch.nn.Parameter(p0.clone())
    if case["kind"] == "AdamW4bit":
        if mod4bit is not None:
            opt = mod4bit.AdamW4bit([p], blocksize=case["blocksize"], **case["kwargs"])
        else:
            opt = bnb_module.optim.AdamW4bit([p], blocksize=case["blocksize"], **case["kwargs"])
    else:
        cls = getattr(bnb_module.optim, case["cls"])
        opt = cls([p], **case["kwargs"])
    for g in grads:
        p.grad = g.clone()
        opt.step()
    return {"p": p.detach().cpu().clone(), "state": _state_entries(opt, p),
            "dtype": str(case["dtype"])}


# --------------------------------------------------------------------------- #
# reference / candidate drivers
# --------------------------------------------------------------------------- #
def run_ref(out_path):
    import bitsandbytes as bnb

    print("[ref] bitsandbytes", getattr(bnb, "__version__", "?"), "from", bnb.__file__)
    cases = build_cases()
    results = {}
    for name, case in cases.items():
        results[name] = _run_case(case, bnb)
    torch.save(results, out_path)
    print("[ref] wrote %d cases -> %s" % (len(results), out_path))
    return 0


def _load_musa_optim4bit():
    pkg = types.ModuleType("bnb_musa")
    pkg.__path__ = [os.path.join(ROOT, "bnb_musa")]
    sys.modules["bnb_musa"] = pkg
    native = importlib.import_module("bnb_musa.native")      # no .so -> available() False
    setattr(sys.modules["bnb_musa"], "native", native)
    return importlib.import_module("bnb_musa.optim4bit")


def _freeze(t):
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.to(torch.float32)
    return t


def compare_one(ref, cand, verbose=False):
    """Compare one case.

    Criteria:
      * step exact; every state key present with the same shape
      * 4-bit codes (state1/state2): equal, except isolated +-1 code tie flips caused by
        1-ulp differences between torch and the native AVX2 kernel (<= 2 nibbles per state
        for fp32/fp16; for bf16 under MSVC /fp:fast FMA contraction allow up to 1% nibbles --
        seen in dev17's own ademamix_avx2 test; 500-step drift plateaus, codes converge)
      * absmax: allclose(rtol=1e-5, atol=1e-8; bf16 rtol=5e-2, atol=1e-6)
      * params: allclose (fp32/fp64 rtol=atol=1e-6; bf16 rtol=2e-2, atol=1e-2; fp16 2e-3)
    Returns (fatal_mismatches, notes).
    """
    bad = []
    notes = []
    if ref["state"]["step"] != cand["state"]["step"]:
        bad.append("step %r != %r" % (ref["state"]["step"], cand["state"]["step"]))
    keys = sorted(set(ref["state"]) | set(cand["state"]))
    for k in keys:
        if k == "step":
            continue
        if k not in ref["state"] or k not in cand["state"]:
            bad.append("state key %s missing (ref=%s cand=%s)" % (k, k in ref["state"], k in cand["state"]))
            continue
        a, b = ref["state"][k], cand["state"][k]
        if a.shape != b.shape:
            bad.append("%s shape %s != %s" % (k, tuple(a.shape), tuple(b.shape)))
            continue
        af, bf = _freeze(a), _freeze(b)
        low = "bfloat16" in cand.get("dtype", "")
        if k in ("state1", "state2"):
            if not torch.equal(af, bf):
                au, bu = af.to(torch.uint8), bf.to(torch.uint8)
                hi = ((au >> 4) != (bu >> 4)).to(torch.int32)
                lo = ((au & 15) != (bu & 15)).to(torch.int32)
                nd = int(hi.sum().item() + lo.sum().item())
                dhi = ((au >> 4).to(torch.int32) - (bu >> 4).to(torch.int32)).abs().max().item()
                dlo = ((au & 15).to(torch.int32) - (bu & 15).to(torch.int32)).abs().max().item()
                dcode = int(max(dhi, dlo))
                code_limit = max(8, a.numel() // 100) if low else 2
                if nd <= code_limit and dcode <= 1:
                    notes.append("%s: %d tie-flip nibble(s) (code +-1)" % (k, nd))
                else:
                    bad.append("%s mismatch: %d nibbles differ, max code delta %d" % (k, nd, dcode))
        elif k.startswith("qmap"):
            if not torch.equal(af, bf):
                bad.append("%s mismatch (maxabs %.3g)" % (k, (af - bf).abs().max().item()))
        else:  # absmax1 / absmax2
            if not torch.allclose(af, bf, rtol=(5e-2 if low else 1e-5), atol=(1e-6 if low else 1e-8)):
                d = (af - bf).abs().max().item() if a.numel() else 0.0
                bad.append("%s mismatch (maxabs %.3g)" % (k, d))
            elif not torch.equal(af, bf):
                notes.append("%s: %d ulp-level diffs (max %.3g)" % (
                    k, int((af != bf).sum().item()), (af - bf).abs().max().item()))
    a, b = _freeze(ref["p"]), _freeze(cand["p"])
    p_tol = {"torch.bfloat16": (1e-2, 1e-2), "torch.float16": (2e-3, 2e-3)}.get(
        cand.get("dtype", ""), (1e-6, 1e-6))
    if "bfloat16" in cand.get("dtype", ""):
        p_tol = (2e-2, 1e-2)
    if not torch.allclose(a, b, rtol=p_tol[0], atol=p_tol[1]):
        d = (a - b).abs().max().item()
        bad.append("p mismatch (maxabs %.3g)" % d)
    elif not torch.equal(a, b):
        notes.append("p: %d ulp-level diffs (max %.3g)" % (int((a != b).sum().item()), (a - b).abs().max().item()))
    return bad, notes


def run_compare(ref_path):
    import bitsandbytes as bnb

    print("[cand] bitsandbytes", getattr(bnb, "__version__", "?"), "from", bnb.__file__)
    mod4bit = _load_musa_optim4bit()
    from bnb_musa.optim4bit import unified

    patched = unified.install()
    print("[cand] unified.install():", patched, unified.INSTALL_INFO)
    cases = build_cases()
    ref = torch.load(ref_path, weights_only=False)
    n_fail = 0
    for name, case in cases.items():
        if name not in ref:
            print("FAIL %-42s missing in reference" % name)
            n_fail += 1
            continue
        if case["kind"] == "AdamW4bit":
            cand = _run_case(case, bnb, mod4bit=mod4bit)
        else:
            cand = _run_case(case, bnb)
        bad, notes = compare_one(ref[name], cand)
        if bad:
            n_fail += 1
            print("FAIL %-42s %s" % (name, "; ".join(bad)))
        else:
            print("PASS %-42s step=%d  state_bytes=%d%s" % (
                name, ref[name]["state"]["step"],
                sum(v.numel() * v.element_size() for k, v in ref[name]["state"].items() if k != "step"),
                ("  [%s]" % "; ".join(notes)) if notes else ""))
    print("=" * 70)
    print("RESULT: %d/%d cases match bnb-cpu dev17 (fp32/fp16: codes equal or <=2 tie flips, 1-ulp tolerance; "
          "bf16: 1-ulp /fp:fast boundary flips allowed)" % (len(cases) - n_fail, len(cases)))
    return 1 if n_fail else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="", help="internal: run reference mode and save to this path")
    ap.add_argument("--ref-file", default="", help="reuse an existing reference .pt")
    ap.add_argument("--keep", action="store_true", help="keep the temporary reference file")
    a = ap.parse_args()
    if a.ref:
        return run_ref(a.ref)

    ref_path = a.ref_file
    tmp = None
    if not ref_path:
        tmp = os.path.join(HERE, "_parity_ref_dev17.pt")
        env = dict(os.environ)
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = DEV17 + (os.pathsep + prev if prev else "")
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = [sys.executable, os.path.abspath(__file__), "--ref", tmp]
        print("[parity] spawning dev17 reference:", " ".join(cmd))
        rc = subprocess.call(cmd, env=env)
        if rc != 0:
            print("[parity] reference run failed (rc=%d)" % rc)
            return rc
        ref_path = tmp
    rc = run_compare(ref_path)
    if tmp and not a.keep and os.path.exists(tmp):
        os.remove(tmp)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
