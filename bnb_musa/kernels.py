# -*- coding: utf-8 -*-
"""kernels.py — 把 bitsandbytes 的纯 PyTorch 量化核注册到 MUSA 设备。

做法：
  1) bitsandbytes/backends/default/ops.py 里的函数全部是 `def _` 装饰器注册，模块里只剩最后一个。
     这里读取它的源码，用自定义 register_kernel 重新 exec 一遍来"捕获"每个函数对象，
     然后把它们原样注册到 "musa" 设备。
  2) 补上 default 后端缺的核：dequantize_4bit.out / dequantize_blockwise.out / gemv_4bit.out /
     int8_vectorwise_dequant / int8_double_quant。
"""
from __future__ import annotations

import inspect
import re

import torch


# --------------------------------------------------------------------------- #
# 捕获 default 后端的纯 torch 实现
# --------------------------------------------------------------------------- #
def _disabled_compile(*args, **kwargs):
    raise RuntimeError("torch.compile disabled in bnb_musa")


def _capture_default_ops():
    import bitsandbytes.backends.default.ops as dops

    src = inspect.getsource(dops)
    # 绝对化相对导入
    src = src.replace("from ..._ops import register_kernel", "register_kernel = _collect")
    src = src.replace("from ..utils import _get_4bit_code", "from bitsandbytes.backends.utils import _get_4bit_code")
    # 关闭 torch.compile（MUSA 上 dynamo 不稳；纯 eager 即可）
    src = src.replace("torch.compile(", "_disabled_compile(")

    captured = {}

    def _collect(qualname, device, fn=None):
        def dec(f):
            captured[qualname] = f
            return f

        if fn is not None:
            return dec(fn)
        return dec

    ns = {
        "__name__": "bnb_musa._default_ops_capture",
        "__file__": getattr(dops, "__file__", "<default_ops>"),
        "torch": torch,
        "_collect": _collect,
        "_disabled_compile": _disabled_compile,
    }
    exec(compile(src, "<bnb_musa default_ops capture>", "exec"), ns)
    return captured


# --------------------------------------------------------------------------- #
# 补缺的核（default 后端没有的）
# --------------------------------------------------------------------------- #
def _dequantize_4bit_out(A, absmax, blocksize, quant_type, shape, dtype, out):
    res = torch.ops.bitsandbytes.dequantize_4bit.default(A, absmax, blocksize, quant_type, shape, dtype)
    out.copy_(res)


def _dequantize_blockwise_out(A, absmax, code, blocksize, dtype, out):
    res = torch.ops.bitsandbytes.dequantize_blockwise.default(A, absmax, code, blocksize, dtype)
    out.copy_(res)


def _gemv_4bit_out(A, B, shapeB, absmax, code, blocksize, out):
    res = torch.ops.bitsandbytes.gemv_4bit.default(A, B, shapeB, absmax, code, blocksize)
    out.copy_(res)


def _int8_vectorwise_dequant(A, stats):
    # 与 bitsandbytes/_ops.py 的 default 实现一致：除 127 → 乘倒数
    return A * stats.view(-1, 1) * 7.874015718698502e-3


def _int8_double_quant(A, threshold=0.0):
    """LLM.int8 双向量化：行向量化 (out_row, row_stats) + 列向量化 (out_col, col_stats)。"""
    device = A.device
    A2 = A.detach().float().clone()  # 用 fp32 计算 absmax，避免 fp16 溢出
    rows = A2.numel() // A2.shape[-1]
    outlier_cols = None
    if threshold > 0.0:
        outliers = A2.abs() >= threshold
        if outliers.any():
            outlier_cols = torch.argwhere(outliers.any(dim=0)).view(-1).to(torch.int64)
            A2[outliers] = 0
        else:
            outlier_cols = torch.empty(0, device=device, dtype=torch.int64)

    row_max = torch.max(A2.abs(), dim=1).values  # (rows,)
    out_row = torch.round(A2 * (127.0 / row_max.clamp(min=1e-12).unsqueeze(-1))).to(torch.int8)

    col_max = torch.max(A2.abs(), dim=0).values  # (cols,)
    out_col = torch.round(A2 * (127.0 / col_max.clamp(min=1e-12).unsqueeze(0))).to(torch.int8)

    if rows > 1 and outlier_cols is not None and outlier_cols.numel():
        out_row[:, outlier_cols] = 0
        out_col[:, outlier_cols] = 0

    return out_row, out_col, row_max.float(), col_max.float(), outlier_cols


_BLOCKSIZE_8BIT_OPTIM = 256


def _dequant_blockwise_8bit(state_u8, absmax, qmap):
    flat = state_u8.reshape(-1)
    vals = qmap.float()[flat.long()]
    n = flat.numel()
    bs = _BLOCKSIZE_8BIT_OPTIM
    scale = absmax.float().repeat_interleave(bs)[:n]
    return vals * scale


def _quant_blockwise_8bit(x_flat_f32, qmap):
    """blockwise 量化：每 256 个元素一个 absmax，最近邻映射到 qmap 的 256 个码。"""
    bs = _BLOCKSIZE_8BIT_OPTIM
    n = x_flat_f32.numel()
    blocks = (n + bs - 1) // bs
    pad = blocks * bs - n
    xb = torch.nn.functional.pad(x_flat_f32, (0, pad)).reshape(blocks, bs)
    absmax = xb.abs().amax(dim=1)
    scaled = xb / absmax.clamp(min=1e-30).unsqueeze(1)
    scaled = scaled.clamp(-1.0, 1.0)
    q = qmap.float()
    mids = (q[:-1] + q[1:]) / 2
    idx = torch.bucketize(scaled.reshape(-1), mids)  # 0..255
    return idx[:n].to(torch.uint8), absmax.float()


def _optimizer_update_8bit_blockwise(
    optimizer_name,
    g,
    p,
    state1,
    state2,
    beta1,
    beta2,
    beta3,
    alpha,
    eps,
    step,
    lr,
    qmap1,
    qmap2,
    absmax1,
    absmax2,
    weight_decay=0.0,
    gnorm_scale=1.0,
    skip_zeros=False,
):
    if skip_zeros:
        raise NotImplementedError("skip_zeros is not supported in bnb_musa's 8bit optimizer")
    name = optimizer_name.lower()
    with torch.no_grad():
        g_f = g.float() * gnorm_scale
        p_f = p.float()
        m = _dequant_blockwise_8bit(state1, absmax1, qmap1).reshape(g.shape)
        if state2 is not None:
            v = _dequant_blockwise_8bit(state2, absmax2, qmap2).reshape(g.shape)

        if name in ("adam", "adamw", "lamb"):
            m = m * beta1 + (1.0 - beta1) * g_f
            v = v * beta2 + (1.0 - beta2) * g_f * g_f
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            if weight_decay > 0.0:
                p_f = p_f * (1.0 - lr * weight_decay)
            denom = (v / bc2).sqrt() + eps
            p_f = p_f - lr * (m / bc1) / denom
            m_u8, am1 = _quant_blockwise_8bit(m.reshape(-1), qmap1)
            state1.copy_(m_u8.reshape(state1.shape))
            absmax1.copy_(am1.reshape(absmax1.shape))
            v_u8, am2 = _quant_blockwise_8bit(v.reshape(-1), qmap2)
            state2.copy_(v_u8.reshape(state2.shape))
            absmax2.copy_(am2.reshape(absmax2.shape))
            p.copy_(p_f.to(p.dtype))
        elif name == "lion":
            if weight_decay > 0.0:
                p_f = p_f * (1.0 - lr * weight_decay)
            upd = m * beta1 + (1.0 - beta1) * g_f
            p_f = p_f - lr * torch.sign(upd)
            m = m * beta2 + (1.0 - beta2) * g_f
            m_u8, am1 = _quant_blockwise_8bit(m.reshape(-1), qmap1)
            state1.copy_(m_u8.reshape(state1.shape))
            absmax1.copy_(am1.reshape(absmax1.shape))
            p.copy_(p_f.to(p.dtype))
        else:
            raise NotImplementedError("bnb_musa: optimizer '%s' is not supported in the 8-bit blockwise path" % optimizer_name)


_EXTRA = {
    "bitsandbytes::dequantize_4bit.out": _dequantize_4bit_out,
    "bitsandbytes::dequantize_blockwise.out": _dequantize_blockwise_out,
    "bitsandbytes::gemv_4bit.out": _gemv_4bit_out,
    "bitsandbytes::int8_vectorwise_dequant": _int8_vectorwise_dequant,
    "bitsandbytes::int8_double_quant": _int8_double_quant,
    "bitsandbytes::optimizer_update_8bit_blockwise": _optimizer_update_8bit_blockwise,
}


_LIBS = []


def _register_musa(qualname, fn):
    """覆盖 torchada 映射到 PrivateUse1 的 CUDA 核（torch.library.Library.impl + allow_override）。"""
    name = qualname.split("::", 1)[-1]
    lib = torch.library.Library("bitsandbytes", "IMPL")
    _LIBS.append(lib)
    lib.impl(name, fn, "PrivateUse1", allow_override=True)


def register_musa_kernels(verbose=False):
    captured = _capture_default_ops()
    # v0.3.0: if the native MUSA library (csrc_musa/libbitsandbytes_musa.so) is available,
    # replace the hot 4-bit ops with native-first wrappers (fallback = captured torch impl).
    try:
        from . import native as _native

        if _native.available():
            _native.wrap_captured(captured)
    except Exception:  # noqa: BLE001 - native is strictly optional
        pass
    registered, failed = [], []
    for qualname, fn in captured.items():
        try:
            _register_musa(qualname, fn)
            registered.append(qualname)
        except Exception as e:  # noqa: BLE001
            failed.append((qualname, repr(e)[:160]))
    for qualname, fn in _EXTRA.items():
        if qualname in captured:
            continue
        try:
            _register_musa(qualname, fn)
            registered.append(qualname)
        except Exception as e:  # noqa: BLE001
            failed.append((qualname, repr(e)[:160]))
    if verbose:
        print("[bnb_musa] captured=%d registered=%d failed=%d" % (len(captured), len(registered), len(failed)))
        for n in registered:
            print("   +", n)
        for n, err in failed:
            print("   !", n, err)
    return {"n_kernels": len(registered), "registered": registered, "failed": failed}
