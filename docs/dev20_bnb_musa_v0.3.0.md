# dev20：bnb_musa v0.3.0 — 原生 MUSA 内核（csrc_musa → libbitsandbytes_musa.so）

> 2026-12-22 ｜ MTT S4000 实测 ｜ 状态：**v0.3.0**（v0.1 纯 torch 核 + v0.2 q3bit/optim4bit + **v0.3 原生 MUSA 内核**）

## TL;DR

v0.3.0 给 bnb_musa 加上了用摩尔线程 **mcc** 编译的原生 MUSA 内核（源码在 `csrc_musa/`，全部开源）：

| 内核（C ABI） | 作用 |
|---|---|
| `bnb_musa_quantize_4bit` | NF4/FP4 blockwise 量化（f32/bf16/f16 输入 → uint8 packed + fp32 absmax） |
| `bnb_musa_dequantize_4bit` | 4-bit 反量化（输出 f32/bf16/f16） |
| `bnb_musa_gemm_4bit` | **fused** `C = A @ dequant_4bit(B)^T`（不落盘 fp32 权重） |
| `bnb_musa_dequantize_3bit` | 3-bit 对称 blockwise 反量化（3 bytes / 8 codes，center=3.5） |
| `bnb_musa_gemm_3bit` | **fused** `x @ dequant_3bit(W)^T`（float32 输出） |
| `bnb_musa_gemm_3bit_transposed` | **fused** `dy @ dequant_3bit(W)`（backward 用） |
| `bnb_musa_optimizer_update_4bit_blockwise` | 4-bit blockwise 优化器更新：AdamW4bit / Lion4bit / SGD4bit / RMSprop4bit / Adagrad4bit / AdEMAMix4bit |
| `bnb_musa_abi_version` | `"bnb_musa-native-0.3.0"` |

**原生优先，纯 torch 回退**：`import bnb_musa` 时自动加载包内的 `libbitsandbytes_musa.so`（或
`BNB_MUSA_NATIVE_LIB=<path>`）；库不存在 / 加载失败 / 形状或 dtype 不支持 / `BNB_MUSA_NATIVE=0` 时，
自动退回 v0.1/v0.2 的纯 torch 实现（结果一致，只是速度慢）。原生内核在 `torch.ops.bitsandbytes.*`
的 kernel 层被替换（`kernels.py` 捕获后由 `native.wrap_captured()` 包一层 native-first wrapper），
`q3bit.py` / `optim4bit/*.py` 在函数内直接分派到原生，接口与以前完全一样。

## 编译（MTT S4000 / MUSA 5.2.0）

```bash
cd csrc_musa && bash build.sh        # 用 /usr/local/musa/bin/mcc（可用 MUSA_HOME / MCC / OUT 覆盖）
# → ../bnb_musa/libbitsandbytes_musa.so  (796,768 B, 7 个导出符号)
# 手工：/usr/local/musa/bin/mcc -shared -fPIC -O3 -o ../bnb_musa/libbitsandbytes_musa.so bnb_musa_kernels.mu
ldd libbitsandbytes_musa.so  →  libmusart.so.5, libstdc++, libm, libc ...
```

只有 **1 个源文件** `csrc_musa/bnb_musa_kernels.mu`（约 31 KB，纯 MUSA C++：`__global__` kernel +
`extern "C"` launcher，无 torch 头文件依赖；Python 侧用 ctypes 传 `data_ptr()` + 当前 stream 句柄
`torch.musa.current_stream().musa_stream`）。类型：`float`、`__mt_bfloat16`（musa_bf16.h）、`__half`（musa_fp16.h）。

## 用法 & 开关

```python
import bnb_musa
from bnb_musa import native
native.status()
# {'enabled': True, 'loaded': True, 'path': '.../bnb_musa/libbitsandbytes_musa.so',
#  'abi': 'bnb_musa-native-0.3.0', 'error': None}
```

- `BNB_MUSA_NATIVE=0`（或 false/off/no）→ 强制纯 torch（默认 1：库能加载就用原生）。环境变量在 import 时读。
- `BNB_MUSA_NATIVE_LIB=/path/to/libbitsandbytes_musa.so` → 指定库路径。
- 回归对照：`tests/bench_native_musa.py` 同一脚本同种子跑两遍（env 0 / 1）存 `compare_0.pt` / `compare_1.pt`，
  `tests/compare_native_results.py` 输出精度 + 加速比报告。

## 实测（MTT S4000：56 SM，torch 2.11.0.post1 + torch_musa 2.11.0.post1 + torchada 0.1.122 + bnb 0.50.2 + py3.10）

### 精度（native vs 纯 torch，同输入同种子；`results/bnb_musa_v030_native_compare.txt`）

| 项目 | 结果 |
|---|---|
| `quantize_4bit` nf4 block=64/128、非对齐 (37×53) | **packed 逐字节 exact_equal=True，absmax 差 0，dequant 差 0** |
| `quantize_4bit` fp4 | **dequant 差 0.0**（完全一致）；packed 字节有差异（block64: 5776/524288 字节）——FP4 码表里有两个都等于 0 的码（index 0 与 8），两者反量化值相同，属等价差异 |
| `gemm_4bit` bf16 / f16 / f32 (64×1024×1024) | rel_err 2.355e-3（bf16 输出舍入）/ 2.936e-4 / **0.0（f32 完全一致）** |
| `Linear4bit` forward / 输入梯度（bf16, nf4+double quant） | rel_err 3.326e-3 / 3.438e-3（bf16 量级） |
| q3bit `quantize_3bit` packed / absmax | **exact_equal=True / 差 0** |
| q3bit `dequantize_3bit` / `gemm_3bit` / `gemm_3bit_transposed` / bf16 gemm | rel_err 6.49e-8 / 2.08e-7 / 2.08e-7 / 2.10e-7 |
| `QuantLinear3bit` 输出 & 三个梯度 | rel_err 9.74e-8 / 1.30e-7 / 1.22e-7 / 1.13e-7 |
| 4-bit 优化器（10 步 / 8 步，n=1024） | 与纯 torch 路径行为一致：AdamW4bit vs AdamW 0.0006；Lion 0.0001；SGD 0.0015；RMSprop 0.0235；Adagrad 0.0024；AdEMAMix 0.0006；state_bytes 相同（1056 / 528 / 1584） |

### 速度（ms/op，warmup 2 + 均值；`results/bnb_musa_v030_native_compare.txt`）

| op | 纯 torch | native | 加速 |
|---|---|---|---|
| `quantize_4bit` 1024×1024 bf16 nf4 | 0.519 | **0.377** | **1.38×** |
| `dequantize_4bit` 1024×1024 → f32 | 0.183 | **0.050** | **3.66×** |
| `gemm_4bit` bf16 64×1024×1024 | 0.243 | **0.220** | **1.10×** |
| `gemm_4bit` bf16 128×2048×2048 | **0.730** | 0.839 | 0.87×（略慢，见限制） |
| `Linear4bit` forward b2×1024×1024 bf16 | 0.318 | **0.253** | **1.26×** |
| q3 `dequantize_3bit` 1024×1024 f32 | 0.557 | **0.050** | **11.2×** |
| q3 `dequantize_3bit` 2048×2048 f32 | 1.658 | **0.118** | **14.1×** |
| q3 `gemm_3bit` 64×1024×1024 f32 | 0.791 | **0.229** | **3.45×** |
| q3 `gemm_3bit` 128×2048×2048 f32 | 2.050 | **0.886** | **2.31×** |
| q3 `gemm_3bit_transposed` 64×1024×1024 f32 | 0.772 | **0.251** | **3.07×** |

### 4-bit 优化器 step（n=262144 = 256×1024，ms/step，warmup 2 + 5 次均值；`results/bnb_musa_v030_optim_*.log`）

| optimizer | 纯 torch | native | 加速 |
|---|---|---|---|
| `AdamW4bit` | 1.208 | **0.155** | **7.8×** |
| `Lion4bit` | 0.767 | **0.062** | **12.4×** |
| `AdEMAMix4bit` | 1.886 | **0.167** | **11.3×** |

## 内核实现要点（踩过的坑）

1. **64 位整数除法是性能杀手**：第一版 GEMM 在 K 循环里用 `absmax[e / blocksize]`，`long long / int`
   被编译成极慢的软件除法 → `gemm_4bit 64×1024×1024` 要 1.91 ms（纯 torch 0.24 ms）。debug 变体实测：
   division 1.843 ms → 换 `e >> shift`（blocksize 是 2 的幂）**0.32 ms**（5.8×）；全内核从 1.9 ms → 0.22 ms。
   q3bit / dequantize_4bit / optimizer 里的 `/ blocksize` 同样全部改为 shift/mask（host 侧 `pow2_shift()` 校验）。
2. **FP4 码表不是 0.0052 而是 0.005208333…**：upstream `functional.get_4bit_type("fp4")` 的原始表
   `[0, 0.0625, 8, 12, 4, 6, 2, 3, -0, -0.0625, -8, -12, -4, -6, -2, -3]` 最后除以 12 归一化；
   照抄旧 fork `utils._FP4_QUANT_TABLE` 的 4 位小数表会让 fp4 反量化 rel_err 1.24e-2。已按真实表重算
   `kFP4_CODE / kFP4_MID / kFP4_ORDER`，修正后 fp4 dequant 与 torch **逐值一致（差 0）**。
3. **码表放 shared memory**（`s_code[16]`）；量化阈值/顺序表 `s_mid[16]/s_ord[16]` 也放 shared memory，
   避免 `__constant__` 分歧索引被 warp 序列化。
4. **GEMM 分块**：BM=32、BN=32、BK=16，256 线程（16×16），每线程 2×2 标量寄存器累加（显式标量而非数组，
   避免 local-memory spill），`fmaf` 累加；56 个 SM 上小 M 也能铺满（64×1024×1024 → 64 blocks）。
   `__syncthreads()` 每 K-step 两次；A tile 512 元素/2 线程，B tile 512 元素（512 线程读、4 字节解 8 个 4bit 权）。
5. **4-bit 优化器内核**：一个 256 线程 block 处理一个 256 元素块；状态 nibble 解包/打包与 torch 约定一致
   （高 nibble=偶数下标、256 元素一个 fp32 absmax、码值 `c*2/15-1`、零块→code 8）；块内 absmax 用 shared
   memory 归约；`rintf` 匹配 `torch.round`。原生路径要求 `n % 256 == 0`，否则回退 torch。
6. 头文件里的 bf16 类型是 `__mt_bfloat16`（不是 `__nv_bfloat16`）；转换用 `__bfloat162float/__float2bfloat16`。
   `mcc -shared -fPIC -O3` 直接出 `.so`（链接 `libmusart.so.5`）。ctypes 里所有指针参数用 `c_void_p` 传
   `data_ptr()`，stream 用 `c_void_p(torch.musa.current_stream().musa_stream or 0)`（默认流为 0）。

## 限制（如实）

- **性能结果混合**：原生在 dequant（3.7×）、q3bit 全家（2.3–14×）、optimizer（7.8–12×）、小 M 的 4bit GEMM
  （1.1–1.3×）上赢；但在大 M（128×2048×2048）的 nf4 GEMM 上 **比纯 torch 慢 ~15%**（0.839 vs 0.730 ms）——
  torch 走的是 bnb 很快的向量化反量化 + MUSA 自家高度优化的 bf16 GEMM。我们保留原生优先是为了小批量/解码
  场景和 q3bit；如果你只跑大 M、纯 nf4，可以 `BNB_MUSA_NATIVE=0` 或后续再调 tile/寄存器分块。
- 原生内核仅支持：packed uint8、float32/bfloat16/float16；`blocksize` 为 2 的幂（32..4096）；
  3-bit `block` 为 2 的幂且 ≥8（默认 64 ✓）；4-bit optimizer 要求 `n % 256 == 0`。不满足 → 自动纯 torch 回退。
- 没做的（v0.3.0 不做，文档明示）：8-bit blockwise 的原生 `dequantize_blockwise` / `optimizer_update_8bit_blockwise`
  （仍为纯 torch）；`Muon4bit` 仍为纯 torch（Newton-Schulz 正交化，fork 里也没有 C 内核）；`gemv_4bit` 走默认
  的 dequant+F.linear（dequant 已被原生加速）；`dequantize_2bit` 纯 torch。
- `.so` 是针对 MTT S4000 / MUSA 5.2.0（编译目标 mp_21）用 mcc 预编译的 Linux x86_64 库；换 GPU/驱动请
  在目标机 `cd csrc_musa && bash build.sh` 重编（`csrc_musa/` 是完整源码）。wheel 标 `py3-none-any` 但内含
  这个 Linux `.so`；加载失败时自动回退纯 torch 不影响正确性。
- FP4 packed 字节在 ±0 等价码处与 torch 的码点选择可能不同（反量化值一致）。

## 文件

```
csrc_musa/
  bnb_musa_kernels.mu      全部原生内核源码（~31 KB，7 个 C ABI 导出）
  build.sh                 mcc 构建脚本 → ../bnb_musa/libbitsandbytes_musa.so
bnb_musa/
  native.py                ctypes 桥 + 原生优先 wrapper（wrap_captured）
  libbitsandbytes_musa.so  预编译库（796,768 B）
  kernels.py（v0.3: 调 wrap_captured）、q3bit.py（分派原生）、optim4bit/*.py（分派原生）
tests/
  bench_native_musa.py      同一脚本 en0/en1 跑精度+计时
  compare_native_results.py 生成对比报告
  test_optim4bit_native.py  优化器 native vs torch（精度/计时/state_bytes）
results/
  bnb_musa_v030_native_compare.txt  （精度 + 加速比）
  bnb_musa_v030_optim_torch.log / _optim_native.log
  bnb_musa_v030_bench_native.log
```
