# -*- coding: utf-8 -*-
"""bnb_musa.optim4bit — 4-bit blockwise optimizer families on MUSA (pure torch).

Ported from bitsandbytes-CPU (dev15) ``bitsandbytes/optim/{adamw4bit,blockwise4bit,muon4bit}.py``.

  · AdamW4bit   — two 4-bit blockwise states (~1.03 B/param)
  · Lion4bit    — one 4-bit state
  · SGD4bit     — momentum (4-bit state)
  · RMSprop4bit — one 4-bit state
  · Adagrad4bit — one 4-bit state
  · AdEMAMix4bit — two 4-bit states, three EMAs
  · Muon4bit    — Muon with a 4-bit packed momentum buffer (~0.52 B/param)

All are fp32-parameter optimizers; 256-element blocks, one fp32 absmax per block,
16 symmetric 4-bit levels.  ``state_bytes()`` reports the actual state bytes.
Use ``.to("musa")`` / create params on musa before constructing the optimizer.
"""
from .adamw4bit import AdamW4bit, BLOCKSIZE
from .blockwise4bit import Lion4bit, SGD4bit, RMSprop4bit, Adagrad4bit, AdEMAMix4bit
from .muon4bit import Muon4bit, zeropower_via_newtonschulz5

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
]
