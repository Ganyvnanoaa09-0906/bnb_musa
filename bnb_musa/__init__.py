# -*- coding: utf-8 -*-
"""bnb_musa — bitsandbytes 0.50.2 + 2/3-bit quant + 4-bit optimizers on Moore Threads MUSA.

用法：
    import bnb_musa          # 自动 import torchada → import bitsandbytes → 注册 musa 核
    import bitsandbytes as bnb
    lin = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.bfloat16).to("musa")

    # v0.2.0: quantization & 4-bit optimizers (pure-torch ports of the bitsandbytes-CPU fork)
    from bnb_musa import q3bit                 # pack/unpack/quantize/dequantize 3/2-bit,
                                               # gemm_3bit, gemm_3bit_transposed,
                                               # QuantLinear3bit, convert_linears_3bit
    from bnb_musa.optim4bit import (AdamW4bit, Lion4bit, SGD4bit, RMSprop4bit,
                                    Adagrad4bit, AdEMAMix4bit, Muon4bit)

原理：
  · torch_musa 的 device type 是 "musa"；bnb 没注册这个设备的 kernel，
    调用会落到 CPU 后端（libbitsandbytes_cpu.so → "not available in CPU-only version"）。
  · 这里把 bnb 自带 `backends/default` 的纯 PyTorch 实现重新注册到 "musa" 设备，
    再补齐 .out 变体、int8_double_quant、int8_vectorwise_dequant 等。
"""
from __future__ import annotations

__version__ = "0.3.0"

_APPLIED = False
_INFO = {}


def apply(verbose: bool = False):
    """幂等地完成 MUSA 后端注册，返回信息 dict。"""
    global _APPLIED
    if _APPLIED:
        return _INFO

    # 1) torchada 必须先于 bitsandbytes（它补上 torch._C._cuda_getCurrentRawStream 等别名）
    try:
        import torchada  # noqa: F401
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "bnb_musa: 需要先安装并导入 torchada（import torchada 失败: %r）。"
            "官方路线：pip install torchada" % (e,)
        )

    import torch
    import bitsandbytes as bnb

    from .kernels import register_musa_kernels

    info = register_musa_kernels(verbose=verbose)
    try:
        bnb.supported_torch_devices.add("musa")
    except Exception:  # noqa: BLE001
        pass
    _INFO.update(info)
    _INFO["bnb_version"] = getattr(bnb, "__version__", "?")
    _APPLIED = True
    if verbose:
        print("[bnb_musa] 已注册 musa 核 %d 个" % info.get("n_kernels", 0))
    return _INFO


apply()

# v0.2.0: MUSA ports of the fork's 2/3-bit quantization and 4-bit blockwise optimizers
from . import q3bit, optim4bit  # noqa: E402,F401

# v0.3.0: native MUSA kernels (csrc_musa -> libbitsandbytes_musa.so). Optional: when the
# library is missing or BNB_MUSA_NATIVE=0, everything falls back to the pure-torch paths.
from . import native  # noqa: E402,F401
