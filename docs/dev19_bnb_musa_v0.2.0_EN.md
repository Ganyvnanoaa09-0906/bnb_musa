# dev19: bnb_musa v0.2.0 — quantization & 4-bit optimizers on MUSA

> 2026-12-22 ｜ tested on MTT S4000 ｜ status: **v0.2.0** (adds to v0.1.0's 4bit/8bit/QLoRA support)

## TL;DR

v0.2.0 ports the two mature "quantization-native" pieces of the bitsandbytes-CPU fork to bnb_musa:

1. **`bnb_musa.q3bit`** — 2/3-bit blockwise quantisation (`pack_3bit/unpack_3bit`, `quantize_3bit/2bit`,
   `dequantize_3bit/2bit`, `gemm_3bit`, `gemm_3bit_transposed`, `QuantLinear3bit`, `convert_linears_3bit`).
   On MUSA it always runs the **pure-torch path** (`native_available() == False`; no CPU native symbols are called).
2. **`bnb_musa.optim4bit`** — 4-bit blockwise optimizer family: `AdamW4bit`, `Lion4bit`, `SGD4bit`,
   `RMSprop4bit`, `Adagrad4bit`, `AdEMAMix4bit`, `Muon4bit` (+ `zeropower_via_newtonschulz5`),
   all device-aware and pure torch, with every state tensor on `musa`.

## Usage

```python
import bnb_musa                                 # must be the first import (torchada → bitsandbytes → kernels)
import torch, torch.nn as nn

from bnb_musa import q3bit
lin = nn.Linear(256, 128, bias=True).to("musa")
ql = q3bit.QuantLinear3bit.from_linear(lin, block=64, lora_r=8, lora_alpha=16)
out = ql(torch.randn(4, 256, device="musa"))    # frozen 3-bit base + trainable LoRA
packed, absmax = q3bit.quantize_3bit(lin.weight.detach(), block=64)
w_dq = q3bit.dequantize_3bit(packed, absmax, lin.weight.shape, block=64)
logits = q3bit.gemm_3bit(x, packed, absmax, block=64)        # x @ dequant(w).T
grad_in = q3bit.gemm_3bit_transposed(dy, packed, absmax, block=64)
q3bit.convert_linears_3bit(model, block=64, lora_r=8)        # in-place; skips lm_head by default

from bnb_musa.optim4bit import AdamW4bit, Lion4bit, SGD4bit, RMSprop4bit, Adagrad4bit, AdEMAMix4bit, Muon4bit
opt = AdamW4bit(model.parameters(), lr=1e-3, weight_decay=0.01)   # fp32 parameters
opt.state_bytes()                                                # actual state bytes
```

## What had to change for the port

`q3bit.py` and `optim/*4bit.py` look for CPU native symbols via ctypes (`cbdequantize_3bit_cpu` /
`cbq3bit_gemm_cpu` / `cbq3bit_gemm_t_cpu` / `coptimizer_update_4bit_blockwise_cpu`) and fall back to pure
torch when missing. The fallback paths contained **CPU assumptions**:

| File | CPU assumption in the original | Change in bnb_musa |
|---|---|---|
| `q3bit.py` | `_native()` tries `from .gdn_cpu import load_native` → calls CPU symbols | `_NATIVE_FORCED_OFF = True` (no gdn_cpu/native on MUSA) → always pure torch |
| `q3bit.py` `_quantize` | `torch.zeros(pad, dtype=flat.dtype)` (CPU) → `torch.cat` with a musa tensor fails | `device=flat.device` |
| `q3bit.py` `QuantLinear3bit.forward` | `F.linear(x2, w, self.bias)`: bias may be fp32 while x is bf16 → dtype mismatch | cast bias `.to(x.dtype)`; same for the no-grad gemm path |
| `optim/adamw4bit.py` | `_QMAP` is a CPU table; `_QMAP[codes_musa]` fails; `state1/state2/absmax1/absmax2` and pad zeros are CPU | new `_qmap_dev(device)` cache; every zeros/empty gets `device=p.device` (`_unpack4`/`_pack4` allocate on the input device) |
| `optim/blockwise4bit.py` | `_deq` uses CPU `_QMAP`; zeros in `_init_state`/`_requant` are CPU | same fixes (`_deq` uses `_qmap_dev(absmax.device)`; zeros get `device=p.device`) |
| `optim/muon4bit.py` | state zeros on CPU | `device=p.device` (rest was already pure torch) |
| all 3 optim files | `_native()` reaches `..gdn_cpu.load_native` | `_FORCED_OFF = True` → `_fallback_step` / `_torch_step` |

`bnb_musa/__init__.py` imports `q3bit` and `optim4bit` at import time; new `bnb_musa/optim4bit/__init__.py`
re-exports the classes; `__version__ = "0.2.0"`. API names match the fork (`_set_force_torch` /
`native_available` / `state_bytes` / `BLOCKSIZE` / `zeropower_via_newtonschulz5` …).

## Measured (MTT S4000: torch 2.11.0.post1 + torch_musa 2.11.0.post1 / MUSA 5.2.0 + torchada 0.1.122 + bnb 0.50.2 + py3.10)

### q3bit (`native_available() == False`, pure torch)

| Test | Result |
|---|---|
| `pack_3bit`/`unpack_3bit` round-trip (37×64 uint8 codes) | equal=True; packed (37,24) uint8; device musa:0 |
| `quantize_3bit`/`dequantize_3bit` 512×512 f32, block=64 | rel_err **0.2157** (docstring says ≈22%); dq float32 musa:0; packed (512,192) uint8 + absmax (512,8) f32 → **0.438 B/param** (10.9% of fp32) |
| same with block=128 | rel_err 0.2353 |
| `quantize_2bit`/`dequantize_2bit` 512×512 | rel_err 0.5058 (experimental); 0.312 B/param |
| non-aligned shape (37×53, pad path) | OK; rel_err 0.2121 |
| `gemm_3bit` (x 8×512) | vs `x @ dequant.T` maxdiff **0.00e+00**; vs full precision rel_err 0.2174; output float32 musa:0 |
| `gemm_3bit_transposed` (dy 8×512) | vs `y @ dequant` maxdiff **0.00e+00** |
| `QuantLinear3bit.from_linear` (256→128, lora_r=8) | packed (128,96), absmax (128,4), lora_A (8,256), lora_B (128,8) — all musa:0 |
| forward vs hand-written reference (base + LoRA) | rel_err **0.00e+00** |
| backward grads (x / lora_A / lora_B) | vs fp32 autograd reference **cos = 1.000000, rel_err = 0.0000** (all three); packed.grad = None (frozen) |
| no_grad (`gemm_3bit` path) | rel diff vs grad-path output 0.00e+00 |
| LoRA trained with `AdamW4bit` for 5 steps | loss 0.1094 → 0.1014 → 0.0615 → 0.0385 → **0.0275**; state_bytes 3168 (3072 LoRA params ≈ 1.03 B/param) |
| `convert_linears_3bit` (3-layer MLP, skip last) | 2 layers replaced; forward/backward OK; 6 trainable tensors / 3,856 params |
| bf16 `QuantLinear3bit` | forward/backward OK; x.grad bf16 finite |

### optim4bit (all state tensors on musa:0)

| Optimizer | Reference | Relative diff (last step) | state_bytes (1024 params) |
|---|---|---|---|
| `AdamW4bit` | `torch.optim.AdamW`, 10 steps, lr 1e-3, wd 0.01 | step1 0.0000 → step2 0.0002 → step5 0.0004 → step10 **0.0006** | **1056 B = 1.031 B/param**; fp32 AdamW 8192 B (8 B/param) → **7.76× less** |
| `Lion4bit` | fp32 Lion reference, 8 steps | 0.0001 | 0.516 B/param |
| `SGD4bit` (momentum=0.9, wd=0.01) | fp32 reference, 8 steps | 0.0014 | 0.516 B/param |
| `RMSprop4bit` (alpha=0.99, wd=0.01) | fp32 reference, 8 steps | 0.0264 | 0.516 B/param |
| `Adagrad4bit` (wd=0.01) | fp32 reference, 8 steps | 0.0025 | 0.516 B/param |
| `AdEMAMix4bit` | fp32 reference, 8 steps | 0.0006 | 1.547 B/param |
| `Muon4bit` (2D 32×48, 6 steps) | fp32 Muon reference (with Newton-Schulz) | 0.0011 | 0.516 B/param |
| `Muon4bit` (1D 512) | finite=True | — | 0.516 B/param |
| `AdamW4bit` n=300 (not multiple of 256) | 3 steps run | finite=True | 528 B = 1.76 B/param (block padding overhead) |

Memory: AdamW4bit two 4-bit states → 1.031 B/param (fp32 AdamW 8 B/param, 7.76× less); one-state family
(Lion/SGD/RMSprop/Adagrad) and Muon4bit momentum → 0.516 B/param (fp32 one state 4 B/param, 7.75× less);
AdEMAMix4bit 1.547 B/param. RMSprop4bit's 2.6% diff comes from taking sqrt of 4-bit-quantized squared-grad
state (quantisation noise on small values) — expected.

Raw outputs: `results/bnb_musa_v020_q3bit_test.out`, `results/bnb_musa_v020_optim4bit_test.out`.

## Limitations

- Pure-torch fallback: no fused kernels; q3bit GEMM dequantises the weight first (`x.float() @ w.t()`).
  Fine for small models / LoRA verification, slow for large-model inference.
- 4-bit optimizers support fp32 parameters only; blocksize fixed at 256 (`BLOCKSIZE`); non-multiples get padding
  overhead (n=300 → 1.76 B/param).
- q3bit 3-bit is stable (rel_err ≈ 0.216), 2-bit is experimental (rel_err ≈ 0.506); the `BNB_Q3BIT_CLIP`
  (`torch.quantile`) branch was not tested on MUSA.
- 3-bit error is by algorithm design (symmetric blockwise 3-bit), not introduced by the port.
- Other v0.1.0 limits unchanged: bound to bnb 0.50.2 source capture, 8-bit optimizers only adam/adamw/lamb/lion,
  requires torchada/torch_musa preinstalled.
