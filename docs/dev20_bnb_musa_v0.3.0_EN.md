# dev20: bnb_musa v0.3.0 — native MUSA kernels (csrc_musa → libbitsandbytes_musa.so)

> 2026-12-22 ｜ tested on MTT S4000 ｜ status: **v0.3.0** (v0.1 pure-torch kernels + v0.2 q3bit/optim4bit + **v0.3 native MUSA kernels**)

## TL;DR

v0.3.0 adds native MUSA kernels compiled with Moore Threads **mcc**; the full source is public in `csrc_musa/`:

| kernel (C ABI) | purpose |
|---|---|
| `bnb_musa_quantize_4bit` | NF4/FP4 blockwise quantization (f32/bf16/f16 in → uint8 packed + fp32 absmax) |
| `bnb_musa_dequantize_4bit` | 4-bit dequantization (out f32/bf16/f16) |
| `bnb_musa_gemm_4bit` | **fused** `C = A @ dequant_4bit(B)^T` (never materialises fp32 weights) |
| `bnb_musa_dequantize_3bit` | symmetric blockwise 3-bit dequant (3 bytes / 8 codes, center=3.5) |
| `bnb_musa_gemm_3bit` | **fused** `x @ dequant_3bit(W)^T` (float32 out) |
| `bnb_musa_gemm_3bit_transposed` | **fused** `dy @ dequant_3bit(W)` (for backward) |
| `bnb_musa_optimizer_update_4bit_blockwise` | 4-bit blockwise optimizer step: AdamW4bit / Lion4bit / SGD4bit / RMSprop4bit / Adagrad4bit / AdEMAMix4bit |
| `bnb_musa_abi_version` | `"bnb_musa-native-0.3.0"` |

**Native first, pure-torch fallback**: on `import bnb_musa` the package loads its bundled
`libbitsandbytes_musa.so` (or `BNB_MUSA_NATIVE_LIB=<path>`). If the library is missing / fails to load / the
shape or dtype is unsupported / `BNB_MUSA_NATIVE=0`, it transparently falls back to the v0.1/v0.2 pure-torch
implementation (same results, slower). For the 4-bit ops the native-first wrappers replace the captured
`torch.ops.bitsandbytes.*` kernels (`kernels.py` → `native.wrap_captured()`); `q3bit.py` / `optim4bit/*.py`
dispatch inside their functions. The public API is unchanged.

## Build (MTT S4000 / MUSA 5.2.0)

```bash
cd csrc_musa && bash build.sh        # uses /usr/local/musa/bin/mcc (override MUSA_HOME / MCC / OUT)
# → ../bnb_musa/libbitsandbytes_musa.so  (796,768 B, 7 exported symbols)
# manual: /usr/local/musa/bin/mcc -shared -fPIC -O3 -o ../bnb_musa/libbitsandbytes_musa.so bnb_musa_kernels.mu
ldd libbitsandbytes_musa.so → libmusart.so.5, libstdc++, libm, libc ...
```

Single source file `csrc_musa/bnb_musa_kernels.mu` (~31 KB; plain MUSA C++: `__global__` kernels +
`extern "C"` launchers; no torch headers). Python loads it through ctypes, passing `data_ptr()` and the
current stream handle `torch.musa.current_stream().musa_stream` (0 = default stream). Types used: `float`,
`__mt_bfloat16` (musa_bf16.h), `__half` (musa_fp16.h).

## Usage & switches

```python
import bnb_musa
from bnb_musa import native
native.status()
# {'enabled': True, 'loaded': True, 'path': '.../bnb_musa/libbitsandbytes_musa.so',
#  'abi': 'bnb_musa-native-0.3.0', 'error': None}
```

- `BNB_MUSA_NATIVE=0` (or false/off/no) → force pure torch (default 1: use native when the lib loads).
- `BNB_MUSA_NATIVE_LIB=/path/libbitsandbytes_musa.so` → explicit library path.
- Regression harness: `tests/bench_native_musa.py` run twice with the same seed (env 0 / 1) writes
  `compare_0.pt` / `compare_1.pt`; `tests/compare_native_results.py` prints the accuracy + speedup report.

## Measured (MTT S4000: 56 SMs; torch 2.11.0.post1 + torch_musa 2.11.0.post1 + torchada 0.1.122 + bnb 0.50.2 + py3.10)

### Accuracy (native vs pure torch, same inputs/seed; `results/bnb_musa_v030_native_compare.txt`)

| item | result |
|---|---|
| `quantize_4bit` nf4 block=64/128 and odd (37×53) | **packed bytes exact_equal=True, absmax diff 0, dequant diff 0** |
| `quantize_4bit` fp4 | **dequant diff 0.0** (identical values); packed bytes differ (block64: 5776/524288 bytes) because the FP4 table has two codes equal to zero (index 0 and 8) — equivalent |
| `gemm_4bit` bf16 / f16 / f32 (64×1024×1024) | rel_err 2.355e-3 (bf16 rounding) / 2.936e-4 / **0.0 (f32 exact)** |
| `Linear4bit` forward / input grad (bf16, nf4+double quant) | rel_err 3.326e-3 / 3.438e-3 (bf16 level) |
| q3bit `quantize_3bit` packed / absmax | **exact_equal=True / diff 0** |
| q3bit `dequantize_3bit` / `gemm_3bit` / `gemm_3bit_transposed` / bf16 gemm | rel_err 6.49e-8 / 2.08e-7 / 2.08e-7 / 2.10e-7 |
| `QuantLinear3bit` output & three grads | rel_err 9.74e-8 / 1.30e-7 / 1.22e-7 / 1.13e-7 |
| 4-bit optimizers (10 / 8 steps, n=1024) | identical behaviour to the torch path: AdamW4bit vs AdamW 0.0006; Lion 0.0001; SGD 0.0015; RMSprop 0.0235; Adagrad 0.0024; AdEMAMix 0.0006; state_bytes equal (1056 / 528 / 1584) |

### Speed (ms/op, warmup 2 + mean; `results/bnb_musa_v030_native_compare.txt`)

| op | pure torch | native | speedup |
|---|---|---|---|
| `quantize_4bit` 1024×1024 bf16 nf4 | 0.519 | **0.377** | **1.38×** |
| `dequantize_4bit` 1024×1024 → f32 | 0.183 | **0.050** | **3.66×** |
| `gemm_4bit` bf16 64×1024×1024 | 0.243 | **0.220** | **1.10×** |
| `gemm_4bit` bf16 128×2048×2048 | **0.730** | 0.839 | 0.87× (slightly slower, see limits) |
| `Linear4bit` forward b2×1024×1024 bf16 | 0.318 | **0.253** | **1.26×** |
| q3 `dequantize_3bit` 1024×1024 f32 | 0.557 | **0.050** | **11.2×** |
| q3 `dequantize_3bit` 2048×2048 f32 | 1.658 | **0.118** | **14.1×** |
| q3 `gemm_3bit` 64×1024×1024 f32 | 0.791 | **0.229** | **3.45×** |
| q3 `gemm_3bit` 128×2048×2048 f32 | 2.050 | **0.886** | **2.31×** |
| q3 `gemm_3bit_transposed` 64×1024×1024 f32 | 0.772 | **0.251** | **3.07×** |

### 4-bit optimizer step (n=262144 = 256×1024, ms/step, warmup 2 + 5 iters; `results/bnb_musa_v030_optim_*.log`)

| optimizer | pure torch | native | speedup |
|---|---|---|---|
| `AdamW4bit` | 1.208 | **0.155** | **7.8×** |
| `Lion4bit` | 0.767 | **0.062** | **12.4×** |
| `AdEMAMix4bit` | 1.886 | **0.167** | **11.3×** |

## Implementation notes (what bit us)

1. **64-bit integer division is a performance killer**: the first GEMM used `absmax[e / blocksize]` in the K
   loop; `long long / int` compiles to a very slow software division → `gemm_4bit 64×1024×1024` took 1.91 ms
   (pure torch 0.24 ms). Debug variants measured: division 1.843 ms → `e >> shift` (blocksize is a power of
   two) **0.32 ms** (5.8×); the whole kernel went 1.9 ms → 0.22 ms. All `/ blocksize` in q3bit /
   dequantize_4bit / optimizer kernels became shift/mask (host-side `pow2_shift()` check).
2. **The FP4 table is not 0.0052 but 0.005208333…**: upstream `functional.get_4bit_type("fp4")` builds
   `[0, 0.0625, 8, 12, 4, 6, 2, 3, -0, -0.0625, -8, -12, -4, -6, -2, -3]` and normalises by 12. Copying the
   old fork's 4-decimal `utils._FP4_QUANT_TABLE` gave fp4 dequant rel_err 1.24e-2. Recomputed
   `kFP4_CODE / kFP4_MID / kFP4_ORDER` from the real table → fp4 dequant now **value-identical to torch (diff 0)**.
3. Code tables in **shared memory** (`s_code[16]`; quantize `s_mid[16] / s_ord[16]`) instead of `__constant__`
   reads with divergent indices (serialised per warp).
4. **GEMM tiling**: BM=32, BN=32, BK=16, 256 threads (16×16), each thread computes 2×2 outputs in explicit
   scalar registers (no arrays → no local-memory spills), `fmaf` accumulation; small tiles keep all 56 SMs busy
   even for small M (64×1024×1024 → 64 blocks). Two `__syncthreads()` per K-step.
5. **4-bit optimizer kernel**: one 256-thread block per 256-element block; nibble packing/unpacking matches
   the torch contract (high nibble = even index, one fp32 absmax per 256 elements, code value `c*2/15-1`,
   zero block → code 8); block absmax via shared-memory reduction; `rintf` matches `torch.round`. The native
   path requires `n % 256 == 0`, otherwise torch fallback.
6. bf16 type in the MUSA headers is `__mt_bfloat16` (not `__nv_bfloat16`); conversions via
   `__bfloat162float/__float2bfloat16`. `mcc -shared -fPIC -O3` directly produces the `.so` (links
   `libmusart.so.5`). ctypes passes all pointer args as `c_void_p` from `data_ptr()`; stream is
   `c_void_p(torch.musa.current_stream().musa_stream or 0)`.

## Limitations (honest)

- **Mixed performance**: native wins on dequant (3.7×), all q3bit ops (2.3–14×), optimizers (7.8–12×) and
  small-M 4-bit GEMM (1.1–1.3×); but for large M (128×2048×2048) nf4 GEMM it is **~15% slower** than pure
  torch (0.839 vs 0.730 ms) — torch uses bnb's fast vectorised dequant + MUSA's tuned bf16 GEMM. Native-first
  is kept for small-batch/decode and q3bit; for large-M pure nf4 workloads set `BNB_MUSA_NATIVE=0` (or tune
  tiles further).
- Native kernels only accept: packed uint8, float32/bfloat16/float16; power-of-two `blocksize` (32..4096);
  q3bit `block` power of two ≥ 8 (default 64 ✓); 4-bit optimizers `n % 256 == 0`. Otherwise automatic
  pure-torch fallback.
- Not in v0.3.0 (stated): native `dequantize_blockwise` / `optimizer_update_8bit_blockwise` (8-bit blockwise
  stays pure torch); `Muon4bit` stays pure torch (Newton-Schulz; the fork has no C kernel either); `gemv_4bit`
  uses the default dequant+F.linear (dequant is now native-accelerated); `dequantize_2bit` pure torch.
- The `.so` is prebuilt for MTT S4000 / MUSA 5.2.0 (mp_21), Linux x86_64; rebuild on another GPU/driver with
  `cd csrc_musa && bash build.sh` (full source included). The wheel is tagged `py3-none-any` but bundles this
  Linux `.so`; if loading fails, pure torch fallback keeps everything correct.
- FP4 packed bytes may pick a different (value-equivalent) code at ±0 ties vs torch.

## Files

```
csrc_musa/
  bnb_musa_kernels.mu      all native kernels (~31 KB, 7 C ABI exports)
  build.sh                 mcc build script → ../bnb_musa/libbitsandbytes_musa.so
bnb_musa/
  native.py                ctypes bridge + native-first wrappers (wrap_captured)
  libbitsandbytes_musa.so  prebuilt library (796,768 B)
  kernels.py (calls wrap_captured), q3bit.py (dispatch), optim4bit/*.py (dispatch)
tests/
  bench_native_musa.py      same script under env 0/1 for accuracy + timing
  compare_native_results.py report generator
  test_optim4bit_native.py  optimizer native vs torch (accuracy/timing/state_bytes)
results/
  bnb_musa_v030_native_compare.txt, bnb_musa_v030_optim_{torch,native}.log, bnb_musa_v030_bench_native.log
```
