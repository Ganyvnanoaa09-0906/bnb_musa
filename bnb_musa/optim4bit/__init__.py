# -*- coding: utf-8 -*-
"""bnb_musa.optim4bit — 4-bit blockwise optimizer families on MUSA (pure torch).

Ported from bitsandbytes-CPU (dev15 ``optim/{adamw4bit,blockwise4bit,muon4bit}.py``;
v0.4.0 adds the dev17 upgrades: configurable blocksize, fp32/bf16/fp16/fp64 params,
unsigned 16-level map for the second moment, and ``optim_bits=4`` on the unified
``bnb.optim.*`` classes).

  · AdamW4bit   — two 4-bit blockwise states (~1.03 B/param), blocksize 64..1024,
                  fp32/bf16/fp16/fp64 params
  · Lion4bit    — one 4-bit state
  · SGD4bit     — momentum (4-bit state)
  · RMSprop4bit — one 4-bit state
  · Adagrad4bit — one 4-bit state
  · AdEMAMix4bit — two 4-bit states, three EMAs
  · Muon4bit    — Muon with a 4-bit packed momentum buffer (~0.52 B/param)

The dedicated classes Lion4bit/SGD4bit/RMSprop4bit/Adagrad4bit/AdEMAMix4bit/Muon4bit keep
the fork's fp32-only / blocksize-256 / symmetric-v semantics (unchanged in dev17).
``AdamW4bit`` follows dev17 (dtype/blocksize/unsigned-v).

Unified entry (dev17): after ``import bnb_musa`` (which calls ``unified.install()``),
``bnb.optim.AdamW(params, optim_bits=4)``, ``Adam``, ``LAMB``, ``SGD`` (momentum), ``LARS``,
``Lion``, ``RMSprop``, ``Adagrad`` and ``AdEMAMix`` keep 4-bit state on MUSA too.

Use ``.to("musa")`` / create params on musa before constructing the optimizer.
"""
from .adamw4bit import AdamW4bit, BLOCKSIZE, BLOCK_SIZES
from .blockwise4bit import Lion4bit, SGD4bit, RMSprop4bit, Adagrad4bit, AdEMAMix4bit
from .muon4bit import Muon4bit, zeropower_via_newtonschulz5
from .kernels4bit import (
    OPT_IDS,
    make_qmap_signed,
    make_qmap_unsigned,
    optimizer_update_4bit_blockwise_torch,
)
from . import unified

__all__ = [
    "AdamW4bit",
    "Lion4bit",
    "SGD4bit",
    "RMSprop4bit",
    "Adagrad4bit",
    "AdEMAMix4bit",
    "Muon4bit",
    "zeropower_via_newtonschulz5",
    "BLOCKSIZE",
    "BLOCK_SIZES",
    "OPT_IDS",
    "make_qmap_signed",
    "make_qmap_unsigned",
    "optimizer_update_4bit_blockwise_torch",
    "unified",
]
