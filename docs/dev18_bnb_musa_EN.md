# dev18: bnb_musa — bitsandbytes on Moore Threads (MUSA)

> 2026-12-22 ｜ tested on MTT S4000 ｜ status: **v0.1 working**

## TL;DR

`bnb_musa` is a patch package: after `import bnb_musa`, bitsandbytes 0.50.2's
**4-bit (nf4/fp4 + double quant) `Linear4bit`, 8-bit (LLM.int8) `Linear8bitLt`,
8-bit optimizers (Adam8bit / AdamW8bit / Lion8bit / Adam32bit), HF `BitsAndBytesConfig`
loading, and PEFT LoRA (QLoRA) training** all work on MUSA devices.

## Root cause — why it failed before

| Symptom | Cause |
|---|---|
| `import bitsandbytes` without importing torchada → `AttributeError: module 'torch._C' has no attribute '_cuda_getCurrentRawStream'` | `torch.cuda.is_available()` is reported True by torch_musa/torchada → bnb imports `backends/cuda/ops.py`, which references CUDA-only stream helpers at module import (torchada patches those aliases once imported) |
| After `import torchada`, bnb imports, but any call (`quantize_4bit`, `int8_vectorwise_quant`, …) raises `RuntimeError: Method 'cquantize_blockwise_...' not available in CPU-only version of bitsandbytes` | torchada maps `torch.library` `"CUDA"` dispatch keys → `PrivateUse1` (musa's dispatch key), so bnb's CUDA kernels get registered there; but `torch.version.cuda = None` → cextension selects `libbitsandbytes_cpu.so` (CPU-only native lib that lacks those CUDA functions) |
| Forcing `torch.version.cuda='12.4'` to load `libbitsandbytes_cuda124.so` | no CUDA runtime: `libcudart.so.12: cannot open shared object file` |

Conclusion: **we cannot use the CUDA native library path; we need MUSA-capable pure-PyTorch kernels.**

## What we did

1. `bnb_musa/kernels.py` reads the source of `bitsandbytes/backends/default/ops.py`
   (its 12 functions are all decorated with `@register_kernel(..., "default")` as `def _`,
   so a plain import only keeps the last one). It disables `torch.compile(`, fixes the relative
   imports, re-`exec`s the source with a *capturing* `register_kernel`, and obtains **all**
   pure-PyTorch implementations.
2. It **overrides** the kernels under musa's `PrivateUse1` dispatch key via
   `torch.library.Library("bitsandbytes", "IMPL").impl(name, fn, "PrivateUse1", allow_override=True)`.
   (Plain `torch.library.register_kernel(..., "musa")` is rejected:
   "already a kernel registered from python overriding ... for PrivateUse1 dispatch key".)
3. It adds 6 kernels missing from the `default` backend:
   - `dequantize_4bit.out` / `dequantize_blockwise.out` / `gemv_4bit.out` (out= variants: call default + `copy_`)
   - `int8_vectorwise_dequant` (`A * stats * 1/127`, as in `_ops.py`)
   - `int8_double_quant` (row/col absmax quantization + outlier-column zeroing)
   - `optimizer_update_8bit_blockwise` (blockwise-256 quantized-state Adam/AdamW/LAMB/Lion update)
4. Adds `"musa"` to `bnb.supported_torch_devices`; `import bnb_musa` auto-imports
   `torchada` → `bitsandbytes`, then applies (idempotent).

**19** musa kernels registered (13 captured + 6 extra), 0 failures.

## Measured (MTT S4000: torch 2.11.0.post1 + torch_musa 2.11.0.post1 / MUSA 5.2.0 + torchada 0.1.122 + bnb 0.50.2 + py3.10)

| Test | Result |
|---|---|
| `quantize_4bit/dequantize_4bit` nf4/fp4 × compress_statistics T/F (256×256 bf16) | all OK; reconstruction rel_err **nf4 ≈ 0.092**, **fp4 ≈ 0.123** |
| `bnb.nn.Linear4bit` forward (nf4/fp4 × double-quant T/F; 256→128 bf16) | all OK; vs fp32 dequant reference **0.0021–0.0023** (bf16 rounding level), finite |
| `Linear4bit` backward (grad wrt input x) | OK; vs fp32 autograd reference **cos = 1.00000**, rel_err **0.0028** |
| 1024×1024 nf4 forward (bf16, batch 2) | ≈ **1.6 ms/call**, rel_err 0.0022 |
| 3D input + bias=None (fp4 fp16) | OK |
| `bnb.nn.Linear8bitLt` forward (has_fp16_weights=False / True) | both OK; vs dequant-fp32 reference **0.0062 / 0.0069** |
| `bnb.optim.Adam8bit` (5 steps vs `torch.optim.AdamW`, 256×256) | **rel_diff = 0.0000** every step |
| `Adam32bit` / `AdamW8bit` / `Lion8bit` | OK |
| PEFT 0.21.3 LoRA on two bnb `Linear4bit` layers | OK; 4 LoRA tensors (6,144 params) trainable, 3 steps loss/grad fine |
| HF transformers 5.13 tiny Llama (hidden 128, 2 layers) `load_in_4bit` (nf4+double quant+bf16 compute) | OK; 14 `Linear4bit` layers; loss 5.537; lm_head grad finite after backward |
| HF tiny Llama + PEFT LoRA (r=8, q_proj/v_proj, gradient_checkpointing) | OK; trainable **8 tensors / 8,192 params**; 2 steps loss **5.6222 → 5.5372**, grad_norm 1.06 → 0.88 |
| HF `load_in_8bit` | OK; loss 5.6648, modules are `Linear8bitLt` |

Raw outputs: `bnb_musa/results/bnb_musa_test{2..6}.out`.

## Usage

```python
import bnb_musa          # MUST be the first import (auto: torchada → bitsandbytes → register kernels)
import torch, bitsandbytes as bnb
from transformers import BitsAndBytesConfig, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

lin = bnb.nn.Linear4bit(1024, 1024, compute_dtype=torch.bfloat16, quant_type="nf4").to("musa")
```

- After `pip install bnb_musa`, just `import bnb_musa` (no manual `sys.path`). Without installing,
  `sys.path.insert(0, "/root/autodl-tmp")` also works.
- ⚠️ **Do NOT `import bitsandbytes` / `import peft` first**: without torchada's patches they fail at
  import time with `torch._C has no attribute '_cuda_getCurrentRawStream'`. `import bnb_musa` first.
- `import torchada` prints a few INFO log lines; harmless.

## Limitations (honest)

- **Performance**: 4-bit forward is a pure-torch "dequantize whole block + F.linear" path, no fused
  kernels; fine for small layers/models and QLoRA training, noticeably slower than CUDA for large-model
  inference. `torch.compile` is disabled (eager).
- **Version-bound**: relies on capturing `bitsandbytes 0.50.2`'s `backends/default/ops.py` source; a
  different bnb version may need re-adaptation.
- **8-bit training**: `Linear8bitLt` forward (incl. outlier mixed-precision path) is verified;
  numeric validation of `int8_double_quant`'s backward path was not done (QLoRA does not use it).
- **8-bit optimizers**: only adam / adamw / lamb (adam semantics) / lion; `skip_zeros=True` unsupported (raises).
- Requires `torchada` preinstalled (official route). `torch_musa` comes from Moore Threads' own index
  and is not on PyPI.
- This is a *working* fallback implementation, not a CUDA-level performance optimization.

## Files

```
bnb_musa/__init__.py          auto apply() at import (idempotent)
bnb_musa/kernels.py           capture default kernels + extras + override registration on PrivateUse1
docs/dev18_bnb_musa.md        Chinese notes (this doc's sibling)
docs/dev18_bnb_musa_EN.md     English notes (this file)
tests/test_bnb_musa_*.py      test2~6 scripts (4bit / grad / optim / PEFT / HF QLoRA)
bnb_musa/results/             raw MTT outputs
```
