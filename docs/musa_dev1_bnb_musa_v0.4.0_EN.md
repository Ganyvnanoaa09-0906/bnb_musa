# bnb_musa v0.4.0 (MUSA dev1) — the 4-bit optimizer upgrade ported from bnb-cpu dev17

> 2026-12-27 | verified on MTT S4000 | status: **v0.4.0 available** (MUSA-side numbering is dev1; `dev17` is the CPU-side bnb-cpu build number — it is only the source of these changes)

## TL;DR

This migration takes only the **device-independent** results of bnb-cpu: the 4-bit optimizer
upgrades from the CPU-side dev17 branch.  Everything below was verified on the MTT S4000:

1. **AdamW4bit upgrade** (dev17 semantics)
   - `blocksize` in `64 / 128 / 256 / 512 / 1024` (default 256)
   - param dtypes `float32 / bfloat16 / float16 / float64` (math in fp32, stored back in the param dtype)
   - second moment v >= 0 now uses a **16-level unsigned map** `code -> code/15` (the old
     symmetric map had only 8 positive levels)
2. **Generic pure-torch 4-bit update kernel** `optimizer_update_4bit_blockwise_torch`:
   follows the dev17 scalar C kernel for the six optimizer ids `adam / momentum / lion /
   rmsprop / adagrad / ademamix` (256-element blocks, fp32 scalar constants, NaN gradients,
   `skip_zeros`, zero-block codes).
3. **`optim_bits=4` for the unified `bnb.optim.*` classes**: an idempotent runtime patch for
   stock bitsandbytes 0.50.2 covering `Adam / AdamW / LAMB / SGD(momentum) / LARS / Lion /
   RMSprop / Adagrad / AdEMAMix` (incl. `t_alpha`/`t_beta3` schedules); tiny params below
   `min_8bit_size` keep fp32 state; `optim_bits=8/32` pass through untouched.
   - state: two-state `ceil(n/2)*2 uint8 + ceil(n/256)*2 fp32` => **1.03125 B/param**;
     one-state families 0.516 B/param; AdEMAMix 1.547 B/param
4. **Native MUSA kernel updated** (`csrc_musa/bnb_musa_kernels.mu`): second moment switched to
   the unsigned 16-level map (`q4_deq_v_elem` / `q4_requant_code_u`), ABI changed from
   `bnb_musa-native-0.3.0` to `bnb_musa-native-0.4.0`.
   - native first: on MUSA / fp32 params / blocksize 256 / n % 256 == 0 / `skip_zeros=False`
   - everything else (bf16/fp16/fp64, other block sizes, unaligned n, `skip_zeros=True`, n < 256 ...)
     falls back to the pure-torch path automatically
   - **a stale v0.3.0 `.so` (old code map) is rejected by the ABI check and falls back to torch**
     instead of computing wrong numbers

## Not migrated (out of scope)

| Item | Reason |
|---|---|
| AVX2 / AVX-512 / NEON / OpenMP CPU kernels, foreach multi-tensor C path, `gemv_fp16w` | CPU-only, unusable on MUSA |
| bnb-cpu dev18 OpenCL backend (`bitsandbytes.opencl`) | a different accelerator path (iGPU), unrelated to MUSA |
| 2-bit σ-Lloyd–Max weights / mixed-precision research scripts | research code (SD1.5 2-bit is still a negative result), not a library API |
| EFST (frozen-expert + expert LoRA) | outside this 4-bit optimizer sync |
| more 8-bit optimizer families and `skip_zeros=True` for them | stock bnb 0.50.2 MUSA 8-bit fallback kernels still cover only adam/adamw/lamb/lion (unchanged from v0.3.0) |

## A native AVX2 AdEMAMix bug found in bnb-cpu dev17 — fixed in the CPU repo (commit `1543bb75`)

The 2-state vector path `optimizer_4bit_blockwise_avx2` in `csrc/cpu_ops.cpp` computes the
**Adam** update for **AdEMAMix** (`p + step_size * m / (sqrt(v) + c2*eps)`) and **ignores
`alpha` and the slow EMA `s3`** (only the scalar tail uses the correct `opt_update_p`).
Measured on the dev17 worktree with AdEMAMix `optim_bits=4`: `alpha=5` and `alpha=0` produce
**bit-identical** results after 3 steps.  bnb_musa's pure-torch path and the native MUSA
kernel both implement the **correct** AdEMAMix formula (same as dev17's scalar kernel).

Fixed on the bnb-cpu dev17 branch (`perf/4bit-avx2-optimizer`, commit `1543bb75`): the vector
path now uses the scalar `opt_update_p` formula for `optimizer_id == ademamix`
(`p -= lr*((m/c1 + alpha*s3)/(sqrt(v)/c2 + eps))`, then the `(1 - lr*wd)` decay), plus a new
regression test `scripts/test/test_optimizer_4bit_ademamix_avx2.py` (AVX2 vs scalar with
`BNB_CPU_NO_AVX2=1`: alpha=5/0/2, schedules, odd/small n, bf16, AdamW/Lion sanity; it fails
5 cases on the old DLL and passes after the fix).  The dev17 4-bit suite (optim_bits / cpu /
1state / dtype / blocksize / foreach / ademamix_avx2) passes with the rebuilt DLL.  With the
fix, `cpu_parity_v040.py` here runs AdEMAMix on the full-size (n=4096) AVX2 path again and
still passes 42/42 (state codes identical).

## Usage

```python
import bnb_musa                          # registers MUSA kernels + installs the optim_bits=4 patch
import torch, bitsandbytes as bnb
from bnb_musa.optim4bit import AdamW4bit, BLOCK_SIZES

# 1) dedicated class (dev17): blocksize x dtype matrix
opt = AdamW4bit(model.parameters(), lr=1e-4, weight_decay=0.01, blocksize=128)

# 2) unified bnb.optim classes with 4-bit state
opt = bnb.optim.AdamW(model.parameters(), lr=1e-3, optim_bits=4, min_8bit_size=1)
opt = bnb.optim.Lion(model.parameters(), lr=1e-4, optim_bits=4, min_8bit_size=1)
opt = bnb.optim.AdEMAMix(model.parameters(), lr=1e-3, optim_bits=4, alpha=5.0)

# 3) low-level (same argument order as the fork's optimizer_update_4bit_blockwise)
from bnb_musa.optim4bit import make_qmap_signed, make_qmap_unsigned, optimizer_update_4bit_blockwise_torch
```

> `import bnb_musa` must come before `import bitsandbytes` (unchanged since v0.1.0).
> Native / pure-torch switch: env `BNB_MUSA_NATIVE=0`, or runtime `bnb_musa.native.set_enabled(False)`.

## Measurements (MTT S4000: torch 2.11.0.post1 + torch_musa 2.11.0.post1 / MUSA 5.2.0 + torchada 0.1.122 + bitsandbytes 0.50.2 + Python 3.10.12)

`tests/test_v040_musa.py` (raw output in `results/bnb_musa_v040_musa_test.out`):

| Test | Result |
|---|---|
| native library ABI | `bnb_musa-native-0.4.0` loaded (rebuilt with mcc, see `results/bnb_musa_v040_native_build.log`) |
| AdamW4bit blocksize(5) x dtype(4) matrix (n=4096, 3 steps) | 20/20 PASS (finite, state on musa, expected state bytes) |
| AdamW4bit unaligned n=1000 / 4097 | PASS (pure-torch path) |
| native AdamW4bit vs pure torch (n=8192, 4 steps) | **0 differing state-code nibbles**; absmax rel diff <= 1.3e-7; p max abs diff 2.38e-7 |
| unified `optim_bits=4`, ten cases (9 families + AdEMAMix schedule, n=8192, 4 steps) | all PASS; state shapes match the dev17 contract; 1.031 / 0.516 / 1.547 B/param |
| `AdamW(optim_bits=4)` vs `AdamW4bit` | bit-identical (n=8192, 4 steps) |
| unified native vs torch (AdamW/Adam/SGD/Lion/RMSprop/Adagrad/AdEMAMix) | p max abs diff <= 4.77e-7 (Lion: 0) |
| fallbacks | small param keeps fp32 state; bf16 / n=8195 take the torch path; `optim_bits=8` unchanged |
| speed (AdamW4bit, n=1,048,576) | native **0.459 ms/step** vs torch **2.207 ms/step** => **4.81x** |

## CPU parity (local, against the real bnb-cpu dev17 native kernels)

- `tests/cpu_parity_v040.py`: **42/42 pass**. AdamW4bit 5 block sizes x 4 dtypes, unaligned
  n=300/1000/4097, nine unified families, AdamW bf16/fp16/fp64, `min_8bit_size` default/fallback,
  AdEMAMix schedule, n=4097.  Criteria: state codes equal (across all 42 cases only 2 single-nibble
  +-1 tie flips caused by 1-ulp absmax differences); absmax/params within 1-ulp tolerance.
- `tests/cpu_selftest_v040.py`: all PASS (matrix, family layouts, AdamW(4)==AdamW4bit, `skip_zeros`,
  non-finite gradients, `optim_bits=8/32` untouched, `install()/uninstall()` idempotence).
- The 1-ulp differences vs dev17's native AVX2 kernel come from CPU compiler FMA contraction /
  association order, not from semantics; state codes agree.

## Layout / files

```
bnb_musa/optim4bit/kernels4bit.py   NEW: pure-torch generic 4-bit blockwise update (6 optimizer ids; 256 blocks;
                                   fp32 scalar constants; unsigned v map; NaN / skip_zeros / zero-block codes;
                                   blocksize argument; device-agnostic)
bnb_musa/optim4bit/adamw4bit.py    UPDATE: BLOCK_SIZES, dtype checks, unsigned v, device-aware; _musa_try native
                                   dispatch (ABI 0.4.0)
bnb_musa/optim4bit/unified.py      NEW: install()/uninstall(); optim_bits=4 runtime patch for Optimizer2State /
                                   Optimizer1State / AdEMAMix; _native_4bit_try native-first
bnb_musa/optim4bit/__init__.py     exports the new API
bnb_musa/__init__.py               __version__ = 0.4.0; apply() installs the unified patch
bnb_musa/native.py                 optimizer_available() (ABI 0.4.0 gate), set_enabled(), ABI check in native call
csrc_musa/bnb_musa_kernels.mu      unsigned 16-level v map (q4_deq_v_elem / q4_requant_code_u); ABI -> 0.4.0
tests/test_v040_musa.py            on-device MUSA test script
tests/cpu_parity_v040.py           CPU parity against bnb-cpu dev17 native kernels (child process, dev17 reference)
tests/cpu_selftest_v040.py         CPU self-test without a reference
results/bnb_musa_v040_*.log|out    raw outputs
```

### Key semantics (aligned with the dev17 scalar kernel)

- 4-bit packing: `state = ceil(n/2) uint8`, high nibble = even index; `absmax = ceil(n/BS) fp32`
- first moment m / slow EMA s3: 16-level symmetric map `qmap1[c] = c*2/15 - 1` (all-zero block -> code 8)
- second moment v >= 0: 16-level unsigned map `qmap2[c] = c/15`; non-zero blocks use codes 1..15 (0 is reserved for all-zero blocks)
- block absmax = max|new state| (NaN counts as 0); requant `rint((s/am + 1)*7.5)` (symmetric) / `rint(s/am*15)` (unsigned), clamped
- 2-state (adam/ademamix): non-finite grads leave p unchanged and zero both states; 1-state (momentum/lion/rmsprop/adagrad): with `skip_zeros=True`, `g == 0` elements leave state and param untouched
- decay: Adam/AdEMAMix multiply by `(1 - lr*wd)` after the update; Lion decays p first then subtracts `lr*sign(interp)`; momentum/rmsprop/adagrad add `p*wd` to the gradient (same as the dev17 kernel)

## Limits / notes

- The native 4-bit optimizer path needs fp32 + n%256==0 + blocksize 256 + `skip_zeros=False`; everything else is pure torch (correct, slower — see the speed row above).
- Unified `optim_bits=4` is a **runtime patch** (stock bitsandbytes 0.50.2 does not know 4-bit state).  If the
  installed bitsandbytes already ships `functional.optimizer_update_4bit_blockwise` (bnb-cpu dev17+), `unified.install()` skips itself (returns False).
- The unified patch touches `Optimizer2State` / `Optimizer1State` / `AdEMAMix`; `Paged*` subclasses inherit these methods and also get 4-bit state (paged behaviour not specifically tested on MUSA).
- Dedicated `Lion4bit` / `SGD4bit` / `RMSprop4bit` / `Adagrad4bit` / `AdEMAMix4bit` / `Muon4bit` keep the dev15/dev16 contract (fp32, blocksize 256, symmetric v) — matching the bnb-cpu dev17 branch, where they were not upgraded.
- The native MUSA 4-bit optimizer runs fp32 scalar math; differences vs pure torch are at the 1-ulp level (state codes were identical in the test).
- 2-bit σ-Lloyd–Max, EFST, extra 8-bit families (beyond adam/adamw/lamb/lion) and 8-bit `skip_zeros=True` stay as in v0.3.0.
- Verified on MTT S4000 + torch 2.11.0.post1 + torch_musa 2.11.0.post1 + torchada 0.1.122 + bitsandbytes 0.50.2 + Python 3.10;
  other combinations untested.  Rebuild the native library with `cd csrc_musa && bash build.sh` (writes `../bnb_musa/libbitsandbytes_musa.so`).
