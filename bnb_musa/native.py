# -*- coding: utf-8 -*-
"""native.py — ctypes bridge to the native MUSA kernels (csrc_musa/libbitsandbytes_musa.so).

The shared library is built with the Moore Threads MUSA compiler (mcc) from
``csrc_musa/bnb_musa_kernels.mu``.  It is optional: when the library is missing or
``BNB_MUSA_NATIVE=0`` is set, every helper returns ``None`` and the callers fall back
to the pure-PyTorch implementations transparently.

Environment:
  BNB_MUSA_NATIVE=1|0       enable/disable native kernels (default 1 if the lib loads)
  BNB_MUSA_NATIVE_LIB=path  explicit path to libbitsandbytes_musa.so
"""
from __future__ import annotations

import ctypes
import os
from math import prod

import torch

__all__ = [
    "available",
    "optimizer_available",
    "set_enabled",
    "status",
    "abi_version",
    "quantize_4bit_native",
    "dequantize_4bit_native",
    "gemm_4bit_native",
    "dequantize_3bit_native",
    "gemm_3bit_native",
    "gemm_3bit_transposed_native",
    "wrap_captured",
]

_ENV = os.environ.get("BNB_MUSA_NATIVE", "1").strip().lower()
_ENABLED = _ENV not in ("0", "false", "off", "no")

_LIB = None
_TRIED = False
_LIB_PATH = None
_LOAD_ERROR = None

_DT = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}

_QLT = {0: "nf4", 1: "fp4"}
_ORIG = {}  # original pure-torch callables captured from backends/default/ops.py


def _candidate_paths():
    env = os.environ.get("BNB_MUSA_NATIVE_LIB")
    if env:
        yield env
    here = os.path.dirname(os.path.abspath(__file__))
    yield os.path.join(here, "libbitsandbytes_musa.so")
    root = os.path.dirname(here)
    yield os.path.join(root, "csrc_musa", "libbitsandbytes_musa.so")


def _setup(lib):
    c = ctypes
    vp = c.c_void_p
    ll = c.c_longlong
    fp = c.c_void_p   # raw pointers are passed as void* (data_ptr via c_void_p)
    lib.bnb_musa_abi_version.restype = c.c_char_p
    lib.bnb_musa_abi_version.argtypes = []

    lib.bnb_musa_quantize_4bit.restype = c.c_int
    lib.bnb_musa_quantize_4bit.argtypes = [vp, ll, c.c_int, c.c_int, c.c_int, vp, fp, vp]

    lib.bnb_musa_dequantize_4bit.restype = c.c_int
    lib.bnb_musa_dequantize_4bit.argtypes = [vp, fp, ll, c.c_int, c.c_int, c.c_int, vp, vp]

    lib.bnb_musa_gemm_4bit.restype = c.c_int
    lib.bnb_musa_gemm_4bit.argtypes = [vp, c.c_int, c.c_int, c.c_int, c.c_int, vp, fp, c.c_int, c.c_int, vp, vp]

    lib.bnb_musa_dequantize_3bit.restype = c.c_int
    lib.bnb_musa_dequantize_3bit.argtypes = [vp, fp, ll, c.c_int, c.c_int, vp, vp]

    lib.bnb_musa_gemm_3bit.restype = c.c_int
    lib.bnb_musa_gemm_3bit.argtypes = [vp, c.c_int, c.c_int, c.c_int, c.c_int, vp, fp, c.c_int, vp, vp]

    lib.bnb_musa_gemm_3bit_transposed.restype = c.c_int
    lib.bnb_musa_gemm_3bit_transposed.argtypes = [vp, c.c_int, c.c_int, c.c_int, c.c_int, vp, fp, c.c_int, vp, vp]

    lib.bnb_musa_optimizer_update_4bit_blockwise.restype = c.c_int
    lib.bnb_musa_optimizer_update_4bit_blockwise.argtypes = [
        c.c_int, vp, vp, vp, vp, vp, vp, c.c_int, c.c_float, c.c_float, c.c_float, c.c_float, c.c_float,
        c.c_int, c.c_float, c.c_float, vp,
    ]


def _load():
    global _LIB, _TRIED, _LIB_PATH, _LOAD_ERROR
    if _TRIED:
        return _LIB
    _TRIED = True
    if not _ENABLED:
        return None
    for p in _candidate_paths():
        if p and os.path.exists(p):
            try:
                lib = ctypes.CDLL(p)
                _setup(lib)
                _LIB = lib
                _LIB_PATH = p
                return _LIB
            except Exception as e:  # noqa: BLE001
                _LOAD_ERROR = "%s: %r" % (p, e)
    return None


def available() -> bool:
    """True when native MUSA kernels are enabled and loaded."""
    return _load() is not None


def set_enabled(flag: bool) -> None:
    """Enable/disable native kernels at runtime and reset the load cache (for A/B tests)."""
    global _ENABLED, _TRIED, _LIB, _LIB_PATH, _LOAD_ERROR
    _ENABLED = bool(flag)
    _TRIED = False
    _LIB = None
    _LIB_PATH = None
    _LOAD_ERROR = None


_OPTIMIZER_ABI = "bnb_musa-native-0.4.0"


def optimizer_available() -> bool:
    """True when the loaded native library speaks the v0.4.0 4-bit optimizer ABI.

    v0.3.0 libraries hard-code the old *symmetric* map for the second moment; the
    v0.4.0 optimizers use the unsigned 16-level map (bnb-cpu dev17 semantics), so an
    older library must fall back to the pure-torch path.
    """
    lib = _load()
    if lib is None:
        return False
    try:
        return lib.bnb_musa_abi_version().decode("utf-8", "replace") == _OPTIMIZER_ABI
    except Exception:  # noqa: BLE001
        return False


def status() -> dict:
    lib = _load()
    return {
        "enabled": _ENABLED,
        "loaded": lib is not None,
        "path": _LIB_PATH,
        "abi": abi_version() if lib is not None else None,
        "error": _LOAD_ERROR,
    }


def abi_version():
    lib = _load()
    if lib is None:
        return None
    return lib.bnb_musa_abi_version().decode("utf-8", "replace")


def _stream():
    """Current MUSA stream handle (0 for the default stream)."""
    try:
        s = torch.musa.current_stream()
        return int(getattr(s, "musa_stream", 0) or 0)
    except Exception:  # noqa: BLE001
        return 0


def _ptr(t: torch.Tensor):
    return ctypes.c_void_p(t.data_ptr())


# --------------------------------------------------------------------------- #
# 4-bit
# --------------------------------------------------------------------------- #
def quantize_4bit_native(A, blocksize, quant_type, quant_storage):
    """Native quantize_4bit. Returns (packed uint8 [bytes,1], absmax fp32) or None."""
    lib = _load()
    if lib is None or not A.is_musa:
        return None
    if quant_storage != torch.uint8 or quant_type not in ("nf4", "fp4"):
        return None
    dt = _DT.get(A.dtype)
    if dt is None:
        return None
    blocksize = int(blocksize)
    if blocksize <= 0 or blocksize % 2:
        return None
    n = A.numel()
    if n == 0:
        return None
    A2 = A.contiguous()
    nbytes = (n + 1) // 2
    nb = (n + blocksize - 1) // blocksize
    out = torch.empty((nbytes, 1), dtype=torch.uint8, device=A.device)
    absmax = torch.empty(nb, dtype=torch.float32, device=A.device)
    rc = lib.bnb_musa_quantize_4bit(_ptr(A2), ctypes.c_longlong(n), blocksize, 0 if quant_type == "nf4" else 1,
                                    dt, _ptr(out), _ptr(absmax), ctypes.c_void_p(_stream()))
    if rc != 0:
        return None
    return out, absmax


def dequantize_4bit_native(A, absmax, blocksize, quant_type, shape, dtype):
    """Native dequantize_4bit. Returns a tensor of `shape`/`dtype` or None."""
    lib = _load()
    if lib is None or not A.is_musa or not absmax.is_musa:
        return None
    if quant_type not in ("nf4", "fp4") or dtype not in _DT or absmax.dtype != torch.float32:
        return None
    shape = tuple(int(s) for s in shape)
    n = prod(shape)
    if n == 0:
        return None
    A2 = A.contiguous()
    if A2.dtype != torch.uint8:
        A2 = A2.view(torch.uint8)
    ab = absmax.contiguous()
    out = torch.empty(n, dtype=dtype, device=A.device)
    rc = lib.bnb_musa_dequantize_4bit(_ptr(A2), _ptr(ab), ctypes.c_longlong(n), int(blocksize),
                                      0 if quant_type == "nf4" else 1, _DT[dtype], _ptr(out), ctypes.c_void_p(_stream()))
    if rc != 0:
        return None
    return out.view(shape)


def gemm_4bit_native(A, B, shapeB, absmax, blocksize, quant_type, bias=None):
    """Fused C = A @ dequant_4bit(B)^T. A: (..., K); B packed uint8 of shapeB=[N, K]."""
    lib = _load()
    if lib is None or not A.is_musa or not B.is_musa or not absmax.is_musa:
        return None
    dt = _DT.get(A.dtype)
    if dt is None or quant_type not in ("nf4", "fp4") or absmax.dtype != torch.float32:
        return None
    if len(shapeB) != 2:
        return None
    N, K = int(shapeB[0]), int(shapeB[1])
    if A.dim() < 2 or A.shape[-1] != K:
        return None
    if B.dtype != torch.uint8:
        return None
    lead = tuple(A.shape[:-1])
    M = prod(lead)
    if M == 0 or N == 0 or K == 0:
        return None
    if B.numel() < (N * K + 1) // 2 or absmax.numel() < (N * K + blocksize - 1) // blocksize:
        return None
    A2 = A.contiguous().reshape(M, K)
    B2 = B.contiguous()
    ab = absmax.contiguous().reshape(-1)
    out = torch.empty((M, N), dtype=A.dtype, device=A.device)
    rc = lib.bnb_musa_gemm_4bit(_ptr(A2), dt, M, N, K, _ptr(B2), _ptr(ab), int(blocksize),
                                0 if quant_type == "nf4" else 1, _ptr(out), ctypes.c_void_p(_stream()))
    if rc != 0:
        return None
    out = out.reshape(*lead, N)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out


# --------------------------------------------------------------------------- #
# 3-bit
# --------------------------------------------------------------------------- #
def dequantize_3bit_native(packed, absmax, n, block, dtype=torch.float32):
    lib = _load()
    if lib is None or not packed.is_musa or not absmax.is_musa:
        return None
    dt = _DT.get(dtype)
    if dt is None or absmax.dtype != torch.float32 or packed.dtype != torch.uint8:
        return None
    n = int(n)
    block = int(block)
    if block <= 0 or block % 8:
        return None
    p2 = packed.contiguous()
    ab = absmax.contiguous().reshape(-1)
    out = torch.empty(n, dtype=dtype, device=packed.device)
    rc = lib.bnb_musa_dequantize_3bit(_ptr(p2), _ptr(ab), ctypes.c_longlong(n), block, dt, _ptr(out), ctypes.c_void_p(_stream()))
    if rc != 0:
        return None
    return out


def _gemm3_common(fn_name, A, packed, absmax, M, N, K, block):
    lib = _load()
    if lib is None or not A.is_musa or not packed.is_musa or not absmax.is_musa:
        return None
    dt = _DT.get(A.dtype)
    if dt is None or absmax.dtype != torch.float32 or packed.dtype != torch.uint8:
        return None
    A2 = A.contiguous()
    p2 = packed.contiguous()
    ab = absmax.contiguous().reshape(-1)
    out = torch.empty((M, K) if fn_name.endswith("transposed") else (M, N), dtype=torch.float32, device=A.device)
    fn = getattr(lib, fn_name)
    rc = fn(_ptr(A2), dt, M, N, K, _ptr(p2), _ptr(ab), int(block), _ptr(out), ctypes.c_void_p(_stream()))
    if rc != 0:
        return None
    return out


def gemm_3bit_native(x, packed, absmax, block, N, K):
    """x: (M, K); packed 3-bit (N, K). Returns float32 (M, N)."""
    M = x.shape[0]
    return _gemm3_common("bnb_musa_gemm_3bit", x, packed, absmax, M, N, K, int(block))


def gemm_3bit_transposed_native(dy, packed, absmax, block, N, K):
    """dy: (M, N); packed 3-bit (N, K). Returns float32 (M, K)."""
    M = dy.shape[0]
    return _gemm3_common("bnb_musa_gemm_3bit_transposed", dy, packed, absmax, M, N, K, int(block))


# --------------------------------------------------------------------------- #
# 4-bit blockwise optimizer update
# --------------------------------------------------------------------------- #
def optimizer_update_4bit_blockwise_native(opt_id, g, p, state1, state2, absmax1, absmax2,
                                           n, b1, b2, b3, alpha, eps, step, lr, wd):
    """In-place 4-bit blockwise optimizer step on MUSA. n must be a multiple of 256."""
    lib = _load()
    if lib is None or not optimizer_available() or not g.is_musa or not p.is_musa:
        return False
    if state1 is None or absmax1 is None:
        return False
    if state2 is not None and not state2.is_musa:
        return False
    rc = lib.bnb_musa_optimizer_update_4bit_blockwise(
        int(opt_id), _ptr(g), _ptr(p), _ptr(state1),
        _ptr(state2) if state2 is not None else None,
        _ptr(absmax1), _ptr(absmax2) if absmax2 is not None else None,
        int(n), float(b1), float(b2), float(b3), float(alpha), float(eps), int(step), float(lr), float(wd),
        ctypes.c_void_p(_stream()))
    return rc == 0


# --------------------------------------------------------------------------- #
# wrap the pure-torch kernels captured from bitsandbytes.backends.default.ops
# --------------------------------------------------------------------------- #
def wrap_captured(captured):
    """Replace captured default-op callables with native-first wrappers (in place)."""
    if _load() is None:
        return captured

    orig_quant = captured.get("bitsandbytes::quantize_4bit")
    orig_dequant = captured.get("bitsandbytes::dequantize_4bit")
    orig_gemm = captured.get("bitsandbytes::gemm_4bit")
    _ORIG["quantize_4bit"] = orig_quant
    _ORIG["dequantize_4bit"] = orig_dequant
    _ORIG["gemm_4bit"] = orig_gemm

    if orig_quant is not None:
        def quantize_4bit(A, blocksize, quant_type, quant_storage):
            r = quantize_4bit_native(A, blocksize, quant_type, quant_storage)
            if r is not None:
                return r
            return orig_quant(A, blocksize, quant_type, quant_storage)

        captured["bitsandbytes::quantize_4bit"] = quantize_4bit

    if orig_dequant is not None:
        def dequantize_4bit(A, absmax, blocksize, quant_type, shape, dtype):
            r = dequantize_4bit_native(A, absmax, blocksize, quant_type, shape, dtype)
            if r is not None:
                return r
            return orig_dequant(A, absmax, blocksize, quant_type, shape, dtype)

        captured["bitsandbytes::dequantize_4bit"] = dequantize_4bit

    if orig_gemm is not None:
        def gemm_4bit(A, B, shapeB, absmax, blocksize, quant_type, bias=None, absmax_8bit=None,
                      absmax_code=None, absmax_offset=None):
            def _fallback():
                return orig_gemm(A, B, shapeB, absmax, blocksize, quant_type, bias=bias,
                                 absmax_8bit=absmax_8bit, absmax_code=absmax_code, absmax_offset=absmax_offset)

            if not (A.is_musa and B.is_musa and absmax.is_musa):
                return _fallback()
            ab = absmax
            if absmax_8bit is not None:
                # nested (double) quantization: recover the fp32 per-block absmax first
                ab = (torch.ops.bitsandbytes.dequantize_blockwise.default(
                    absmax_8bit, absmax, absmax_code, 256, torch.float32) + absmax_offset)
            r = gemm_4bit_native(A, B, shapeB, ab, blocksize, quant_type, bias=bias)
            if r is not None:
                return r
            return _fallback()

        captured["bitsandbytes::gemm_4bit"] = gemm_4bit

    return captured
