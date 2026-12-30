# bnb_musa — bitsandbytes + quantization & 4-bit optimizers on Moore Threads MUSA

> 状态：**v0.5.0 可用（MUSA dev2，PyPI: bnb-musa==0.5.0）**（2026-12-30，**MTT S4000 实测通过** 7/7 + q3bit/v0.4 回归通过；CPU 纯 torch 对拍 12/12）— 从 bnb-cpu dev17 下放 q3 全参 LSQ 训练（`bnb_musa.q3_train.QuantLinearTrainable` + `replace_linears_q3_lsq`）与 q3bit LoRA 省内存 autograd（`_Q3BaseLinearFn`）。详见 [docs/musa_dev2_bnb_musa_v0.5.0.md](docs/musa_dev2_bnb_musa_v0.5.0.md) — 最近一次 MTT S4000 实测的 4-bit 优化器升级版本为 v0.4.0（[docs/musa_dev1_bnb_musa_v0.4.0.md](docs/musa_dev1_bnb_musa_v0.4.0.md)）。
> 前情：v0.1（4bit/8bit/QLoRA）→ v0.2（q3bit + 4bit 优化器家族）→ v0.3（原生 MUSA 内核 csrc_musa → libbitsandbytes_musa.so，mcc 编译）
> 环境：torch 2.11.0.post1 + torch_musa 2.11.0.post1（MUSA 5.2.0）+ torchada 0.1.122 + bitsandbytes 0.50.2 + Python 3.10

## 一句话

`import bnb_musa` 之后，bitsandbytes 0.50.2 在 MUSA 上有纯 PyTorch 核可用：
**4bit（nf4/fp4 + double quant）`Linear4bit`、`Linear8bitLt`、8bit 优化器、HF `BitsAndBytesConfig`、PEFT QLoRA**；
从 v0.2.0 起还多了 **2/3-bit 量化（q3bit：pack/quantize/dequantize/gemm + `QuantLinear3bit` 冻结 base + LoRA）**
和 **4-bit blockwise 优化器家族（`optim4bit`：AdamW4bit / Lion4bit / SGD4bit / RMSprop4bit / Adagrad4bit / AdEMAMix4bit / Muon4bit）**。
从 v0.4.0 起再加 **4-bit 状态的统一优化器入口**：`bnb.optim.AdamW(..., optim_bits=4)` / `Adam` / `LAMB` / `SGD` / `LARS` / `Lion` / `RMSprop` / `Adagrad` / `AdEMAMix`（含调度），以及 AdamW4bit 的可配置 blocksize（64..1024）与 fp32/bf16/fp16/fp64 参数支持。

## v0.5.0 新增（MUSA dev2）：从 bnb-cpu dev17 下放的 q3 训练升级

- **q3 全参 LSQ 训练**（`bnb_musa/q3_train.py`）：`QuantLinearTrainable`（3-bit 码字 + 可学习 per-block scale，只保存 x/wq/scale 的融合 autograd + 解析 scale 梯度；MUSA 原生 `gemm_3bit`/`dequantize_3bit` 可用时自动走原生）与 `replace_linears_q3_lsq(model)`；支持 dev17 的实验 ste_mode（latent/latent_fp16/codes/codes_ef）。
- **q3bit LoRA 省内存 autograd**（`bnb_musa/q3bit.py`）：`QuantLinear3bit` 的反向不再保留反量化 fp32 base 权重（`_Q3BaseLinearFn`，只存 packed/absmax）。
- **验证**：`tests/cpu_selftest_q3lsq.py` 12/12 PASS（CPU 纯 torch）；`tests/test_q3lsq_musa.py` **7/7 PASS** 于 MTT S4000（LSQ/LoRA 与 CPU 对拍 y/∂x/∂scale/∂bias、无 fp32 权重 saved、no_grad 原生 gemm、替换器、ste 模式）；`test_q3bit_musa.py`、`test_v040_musa.py` 回归通过；`cpu_parity_v040.py` **43/43 PASS**（新增 bf16 AdEMAMix 用例）。详见 [docs/musa_dev2_bnb_musa_v0.5.0.md](docs/musa_dev2_bnb_musa_v0.5.0.md)
- 未下放：CPU AVX2 的 NF4 M=1 v4/v5 内核、iGPU OpenCL 推理、q3 以外的 quant_base 分支（8bit/nf4/fp4/q2）。
## v0.4.0 新增（MUSA dev1）：从 bnb-cpu dev17 迁来的 4-bit 优化器升级

- **AdamW4bit**：`blocksize` ∈ {64,128,256,512,1024}；参数 dtype fp32/bf16/fp16/fp64；二阶矩 v 用 16 级**无符号**码表 `code→code/15`（原来只有 8 个正级）
- **统一 `bnb.optim.*` 的 `optim_bits=4`**（运行时补丁，stock bnb 0.50.2 即可用；若已装 bnb-cpu dev17+ 会自动跳过）：
  覆盖 Adam / AdamW / LAMB / SGD(momentum) / LARS / Lion / RMSprop / Adagrad / AdEMAMix（含 t_alpha/t_beta3 调度）；
  `min_8bit_size` 小参数回退 fp32 状态；`optim_bits=8/32` 不变。状态 1.03125 B/param（两状态）/ 0.516（单状态）/ 1.547（AdEMAMix）
- **原生 MUSA 内核同步**（改 `csrc_musa/bnb_musa_kernels.mu` 并重建 `.so`）：二阶矩改无符号码表；ABI → `bnb_musa-native-0.4.0`。
  MUSA 上 fp32 + n%256==0 + blocksize 256 + `skip_zeros=False` 走原生，其余自动走纯 torch；旧 v0.3.0 `.so` 会被 ABI 检查拒绝并回退（不会算错）
- **MTT S4000 实测**：AdamW4bit 的 5×4 blocksize×dtype 矩阵 PASS；统一 10 组家族 PASS；native vs torch 状态码 **0 个 nibble 不同**（absmax ≤1.3e-7、p ≤2.4e-7）；`AdamW(optim_bits=4) == AdamW4bit` 逐位一致；
  AdamW4bit n=1,048,576 步耗时 **native 0.459 ms vs torch 2.207 ms（4.81×）**
- **CPU 对拍**：与 bnb-cpu dev17 原生内核 42/42 用例通过（状态码一致，2 处单 nibble ±1 tie-flip；absmax/参数 1-ulp 容差内）
- 产物：`tests/test_v040_musa.py`、`tests/cpu_parity_v040.py`、`tests/cpu_selftest_v040.py`；原始输出在 `results/bnb_musa_v040_*`
- **顺带修复了 bnb-cpu dev17 的原生 AVX2 AdEMAMix bug**（CPU 端 commit `1543bb75`）：`optimizer_4bit_blockwise_avx2` 的 2-state 向量路径之前对 AdEMAMix 用了 Adam 更新式、忽略 `alpha`/慢 EMA `s3`（`alpha=5` 与 `alpha=0` 结果逐位相同）；现已改用标量公式并加回归测试。bnb_musa 的 pure-torch 与原生 MUSA 内核本来就实现**正确的** AdEMAMix 公式（与 dev17 标量内核一致）。详见 v0.4.0 文档

## v0.3.0 新增：原生 MUSA 内核（csrc_musa → libbitsandbytes_musa.so）

用摩尔线程 **mcc** 编译的原生内核（源码全部开源在 `csrc_musa/bnb_musa_kernels.mu`，7 个 C ABI 导出）：

- 4bit：`quantize_4bit` / `dequantize_4bit` / **fused `gemm_4bit`**（`C = A @ dequant(B)^T`，不落盘 fp32 权重）
- q3bit：`dequantize_3bit` / **fused `gemm_3bit`** / **fused `gemm_3bit_transposed`**
- 4bit 优化器：`optimizer_update_4bit_blockwise`（AdamW4bit / Lion4bit / SGD4bit / RMSprop4bit / Adagrad4bit / AdEMAMix4bit）
- `bnb_musa_abi_version` → `"bnb_musa-native-0.3.0"`

**原生优先、自动回退**：`import bnb_musa` 时自动加载包内 `libbitsandbytes_musa.so`；库缺失/加载失败/形状或 dtype 不支持时
透明回退 v0.1/v0.2 的纯 torch 路径（结果一致）。开关：`BNB_MUSA_NATIVE=0` 强制纯 torch（默认 1）；`BNB_MUSA_NATIVE_LIB=<path>` 指定库路径。

```bash
cd csrc_musa && bash build.sh        # 需要 /usr/local/musa/bin/mcc；产物写到 ../bnb_musa/libbitsandbytes_musa.so
python -c "import bnb_musa; from bnb_musa import native; print(native.status())"
```

**实测（MTT S4000，56 SM；同脚本同种子 `BNB_MUSA_NATIVE=0` vs `=1`，`results/bnb_musa_v030_native_compare.txt`）**

| op | 纯 torch ms | native ms | 加速 |
|---|---|---|---|
| `quantize_4bit` 1024×1024 bf16 nf4 | 0.519 | 0.377 | **1.38×** |
| `dequantize_4bit` 1024×1024 → f32 | 0.183 | 0.050 | **3.66×** |
| `gemm_4bit` bf16 64×1024×1024 | 0.243 | 0.220 | **1.10×** |
| `gemm_4bit` bf16 128×2048×2048 | 0.730 | 0.839 | 0.87×（略慢，见限制） |
| `Linear4bit` forward b2×1024×1024 bf16 | 0.318 | 0.253 | **1.26×** |
| q3 `dequantize_3bit` 1024×1024 / 2048×2048 f32 | 0.557 / 1.658 | 0.050 / 0.118 | **11.2× / 14.1×** |
| q3 `gemm_3bit` 64×1024×1024 / 128×2048×2048 f32 | 0.791 / 2.050 | 0.229 / 0.886 | **3.45× / 2.31×** |
| q3 `gemm_3bit_transposed` 64×1024×1024 | 0.772 | 0.251 | **3.07×** |
| 4bit 优化器 step（n=262144）：AdamW4bit / Lion4bit / AdEMAMix4bit | 1.208 / 0.767 / 1.886 | 0.155 / 0.062 / 0.167 | **7.8× / 12.4× / 11.3×** |

精度：nf4 packed 逐字节一致；fp4 dequant 差 0（packed 只差在 ±0 等价码）；gemm4 f32 完全一致、bf16 rel 2.36e-3（bf16 舍入）；
q3bit rel ~1e-7；4bit 优化器 rel_diff 与纯 torch 路径相同（AdamW4bit 0.0006 / Lion 0.0001 / …，state_bytes 相同 1056 / 528 / 1584）。

**限制**：原生在 dequant / q3bit / optimizer / 小 M GEMM 上赢，但大 M 的 nf4 GEMM 略慢于纯 torch 的"快速反量化 + MUSA 调优 bf16 GEMM"
（128×2048×2048：0.839 vs 0.730 ms）——可 `BNB_MUSA_NATIVE=0`；原生只支持 uint8 packed + f32/bf16/f16 + 2 的幂 blocksize
（3bit block 为 2 的幂 ≥8；4bit optimizer 要求 n%256==0），否则回退 torch；8bit blockwise 的 dequantize/optimizer 内核与 Muon4bit
仍为纯 torch；`.so` 为 MTT S4000/MUSA 5.2.0 预编译（换卡 `csrc_musa/build.sh` 重编；加载失败自动回退）。详见 `docs/dev20_bnb_musa_v0.3.0.md`。

## 安装

```bash
pip install bnb-musa==0.5.0                          # PyPI: https://pypi.org/project/bnb-musa/ （import 仍是 bnb_musa；旧版 0.4.0 也可装）
# 或本地 wheel：pip install dist/bnb_musa-0.5.0-py3-none-any.whl
# 依赖：bitsandbytes==0.50.2、torchada>=0.1.122（pip 自动装）；torch_musa/torch 需预装自摩尔线程官方源
```

## 用法

```python
import bnb_musa                          # ← 必须第一个 import（会自动 import torchada + bitsandbytes 并注册核）
import torch, bitsandbytes as bnb

# ---- v0.1.0 核心：4bit / 8bit ----
lin = bnb.nn.Linear4bit(1024, 1024, compute_dtype=torch.bfloat16, quant_type="nf4").to("musa")
lin8 = bnb.nn.Linear8bitLt(1024, 1024, has_fp16_weights=False).to("musa")
opt8 = bnb.optim.Adam8bit(lin8.parameters(), lr=1e-3)

# ---- v0.2.0：2/3-bit 量化 + LoRA ----
from bnb_musa import q3bit
ql = q3bit.QuantLinear3bit.from_linear(nn.Linear(1024, 1024).to("musa"), block=64, lora_r=8)
y = ql(torch.randn(2, 1024, device="musa"))          # frozen 3-bit base + trainable LoRA
# 或直接用量化原语：
packed, absmax = q3bit.quantize_3bit(w, block=64)    # (N, K) 权重（musa）→ uint8 packed + fp32 absmax
w_dq = q3bit.dequantize_3bit(packed, absmax, w.shape, block=64)
logits = q3bit.gemm_3bit(x, packed, absmax, block=64)   # x @ dequant(w).T
q3bit.convert_linears_3bit(model, block=64, lora_r=8)   # 原地把 nn.Linear 换成 QuantLinear3bit（默认跳过 lm_head）

# ---- v0.2.0：4-bit blockwise 优化器（fp32 参数）----
from bnb_musa.optim4bit import (AdamW4bit, Lion4bit, SGD4bit, RMSprop4bit,
                                Adagrad4bit, AdEMAMix4bit, Muon4bit)
opt = AdamW4bit(model.parameters(), lr=1e-3, weight_decay=0.01)
opt.state_bytes()      # 实际优化器状态字节数（如 AdamW4bit ≈ 1.03 B/param）

# ---- v0.4.0：统一 bnb.optim 类的 optim_bits=4（全部家族，1.03 B/param 两状态）----
opt = bnb.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, optim_bits=4)
opt = bnb.optim.Lion(model.parameters(), lr=1e-4, optim_bits=4)
opt = bnb.optim.AdEMAMix(model.parameters(), lr=1e-3, optim_bits=4, alpha=5.0)

# ---- v0.4.0：AdamW4bit 可选 blocksize 64..1024 + bf16/fp16/fp32/fp64 参数 ----
opt = AdamW4bit(model.parameters(), lr=1e-4, blocksize=128)
```

⚠️ 注意：
- 不要先 `import bitsandbytes` / `import peft`（没有 torchada 打补丁时它们在 import 期就报
  `torch._C has no attribute '_cuda_getCurrentRawStream'`）。先 `import bnb_musa` 即可。
- `import torchada` 会打印几行 INFO 日志，正常；`google/protobuf` 的 "mate not installed" 警告与本库无关。

## v0.2.0 实测（MTT S4000，2026-12-22）

### q3bit（纯 torch 路径；`native_available() == False`）

| 测试 | 结果 |
|---|---|
| `pack_3bit`/`unpack_3bit` 往返（37×64 uint8 codes） | equal=True；packed (37,24) uint8，全部在 musa:0 |
| `quantize_3bit`/`dequantize_3bit` 512×512 f32，block=64 | rel_err **0.2157**；dq float32 musa:0；**0.438 B/param**（fp32 的 10.9%）；block=128 → 0.2353 |
| `quantize_2bit`/`dequantize_2bit` 512×512 | rel_err 0.5058（实验性）；0.312 B/param |
| 非对齐 shape（37×53，pad 路径） | OK，rel_err 0.2121 |
| `gemm_3bit`（8×512） | vs `x @ dequant.T` maxdiff = 0；vs 全精度 rel_err 0.2174 |
| `gemm_3bit_transposed` | vs `y @ dequant` maxdiff = 0 |
| `QuantLinear3bit.from_linear`（256→128，lora_r=8） | packed/absmax/lora_A/lora_B 全在 musa:0；forward vs 手写参考 rel_err = 0 |
| backward 梯度 | x.grad / lora_A.grad / lora_B.grad 与 fp32 autograd 参考 **cos=1.000000, rel_err=0.0000**；packed.grad=None（冻结） |
| no_grad 的 `gemm_3bit` 路径 | 与 grad 路径输出 rel diff = 0 |
| LoRA 用 `AdamW4bit` 训练 5 步 | loss 0.1094 → 0.1014 → 0.0615 → 0.0385 → 0.0275；state_bytes=3168（3072 个 LoRA 参数） |
| `convert_linears_3bit`（MLP，skip 最后一层） | 替换 2/3 层；forward/backward OK；trainable 6 张量 / 3,856 参数 |
| bf16 `QuantLinear3bit` | forward/backward OK，x.grad bf16 finite |

### optim4bit（纯 torch 路径；全部状态张量在 musa:0）

| 优化器 | 对拍参考（8~10 步） | 相对误差 | state_bytes |
|---|---|---|---|
| `AdamW4bit` | `torch.optim.AdamW`（lr 1e-3, wd 0.01）10 步 | step1 0.0000 → step10 **0.0006** | **1.031 B/param**（1024 参数 → 1056 B；fp32 AdamW 8192 B → **7.76× 省**） |
| `Lion4bit` | fp32 Lion 手写参考 8 步 | 0.0001 | 0.516 B/param |
| `SGD4bit`（momentum 0.9） | fp32 参考 8 步 | 0.0014 | 0.516 B/param |
| `RMSprop4bit` | fp32 参考 8 步 | 0.0264 | 0.516 B/param |
| `Adagrad4bit` | fp32 参考 8 步 | 0.0025 | 0.516 B/param |
| `AdEMAMix4bit` | fp32 参考 8 步 | 0.0006 | 1.547 B/param |
| `Muon4bit`（2D 32×48） | fp32 Muon 参考 6 步（含 Newton-Schulz） | 0.0011 | 0.516 B/param（fp32 momentum 的 1/7.75） |
| `Muon4bit`（1D 512） | finite=True | — | 0.516 B/param |
| 非 256 整数倍 n=300（AdamW4bit） | 3 步跑通 finite=True | — | 528 B（1.76 B/param；block padding 开销） |

> RMSprop4bit 的 2.6% 偏差来自对 4-bit 量化后的平方梯度状态取 sqrt（小值被量化），属预期量化噪声。

## v0.1.0 核心实测（MTT S4000，2026-12-22）

| 测试 | 结果 |
|---|---|
| `quantize_4bit/dequantize_4bit` nf4/fp4 × compress_statistics T/F | 全 OK；重建相对误差 nf4 ≈ 0.092、fp4 ≈ 0.123 |
| `bnb.nn.Linear4bit` forward（nf4/fp4 × double-quant T/F） | 全 OK；相对 fp32 参考误差 ≈ 0.0021~0.0023 |
| `Linear4bit` backward | cos=1.00000，相对误差 0.0028（bf16） |
| 1024×1024 nf4 forward（bf16, batch 2） | ≈ 1.6 ms/次，误差 0.0022 |
| `bnb.nn.Linear8bitLt` forward（has_fp16_weights=False/True） | 全 OK；相对 dequant-fp32 参考误差 0.0062 / 0.0069 |
| `bnb.optim.Adam8bit`（5 步 vs torch.optim.AdamW） | rel_diff = 0.0000（每步一致） |
| `Adam32bit` / `AdamW8bit` / `Lion8bit` | OK |
| PEFT LoRA（玩具 MLP，两个 Linear4bit 层） | OK；4 个 LoRA 张量可训练 |
| HF tiny Llama 4bit `from_pretrained` | OK；loss 5.537；14 个 Linear4bit 层 |
| HF tiny Llama + PEFT LoRA | 8 张量 / 8,192 参数；2 步 loss 5.6222 → 5.5372 |
| HF `load_in_8bit` | OK；loss 5.6648 |

完整输出见 `results/`（v0.1: `bnb_musa_test{2..6}.out`；v0.2: `bnb_musa_v020_q3bit_test.out`、`bnb_musa_v020_optim4bit_test.out`）。

## 原理（v0.1.0 核心）

1. torch_musa 的设备是 `PrivateUse1`（device type `"musa"`）；torchada 把 `torch.library` 的 `"CUDA"` 注册映射到
   PrivateUse1。bnb 导入后其 CUDA 核挂在 musa 上，但 `torch.version.cuda=None` → cextension 选了
   `libbitsandbytes_cpu.so`（CPU-only）→ 一调用就 `not available in CPU-only version of bitsandbytes`。
2. `bnb_musa/kernels.py` 读取 bnb `backends/default/ops.py` 源码、用捕获式 `register_kernel` 重新 exec 拿到全部
   纯 torch 实现，再用 `torch.library.Library("bitsandbytes","IMPL").impl(name, fn, "PrivateUse1", allow_override=True)`
   覆盖（普通 `register_kernel(...,"musa")` 因 PrivateUse1 已被占会报错）。
3. 补 6 个 default 缺的核：`dequantize_4bit.out` / `dequantize_blockwise.out` / `gemv_4bit.out` /
   `int8_vectorwise_dequant` / `int8_double_quant` / `optimizer_update_8bit_blockwise`。
   共注册 **19** 个 musa 核（captured 13 + extra 6），0 失败。
4. `bnb.supported_torch_devices` 加 `"musa"`；`import bnb_musa` 自动 `import torchada` → `import bitsandbytes` → apply。

### v0.2.0 迁移的改动

- **q3bit**（来自 bitsandbytes-CPU fork `q3bit.py`）：`_NATIVE_FORCED_OFF = True` 强制纯 torch（MUSA 无 CPU native 库）；
  `_quantize` 的 pad 零张量改为 `device=flat.device`；`QuantLinear3bit.forward` 的 bias 先 `.to(x.dtype)`；
  `gemm_3bit` / `gemm_3bit_transposed` 走 `dequantize_3bit` 后的 `x.float() @ w.t()`。API 与 fork 一致
  （pack_3bit/unpack_3bit、quantize_3bit/2bit、dequantize_3bit/2bit、gemm_3bit、gemm_3bit_transposed、
  QuantLinear3bit、convert_linears_3bit、native_available；`_set_force_torch` 保留）。
- **optim4bit**（来自 fork `optim/{adamw4bit,blockwise4bit,muon4bit}.py`）：`_FORCED_OFF = True` 永远走纯 torch；
  状态张量（state1/state2/absmax1/absmax2）与 pad 全部建在 `p.device`；`_QMAP` 按设备缓存（`_qmap_dev`），
  `_unpack4`/`_pack4` 的输出张量也在输入 device 上；`muon4bit` 的状态同理。新增 `bnb_musa/optim4bit/__init__.py` 统一导出。
- `bnb_musa/__init__.py` import 时挂上 `q3bit` 与 `optim4bit` 子模块（`__version__ = "0.2.0"`），并新增 `pyproject.toml`。

## 限制 / 注意

- **性能**：全部是纯 torch fallback（4bit forward = 整块反量化 + `F.linear`；q3bit GEMM 也要先反量化），
  无 fused kernel、`torch.compile` 禁用；小模型/QLoRA 验证可用，大模型推理明显慢于 CUDA 版。
- **版本绑定**：按 bitsandbytes 0.50.2 的 `backends/default/ops.py` 捕获；换 bnb 版本需适配。
- **4-bit 优化器**：v0.4.0 起 `AdamW4bit` 支持 fp32/bf16/fp16/fp64 与 blocksize 64..1024；统一 `optim_bits=4` 的补丁对 fp32 参数 + n%256==0 走原生 MUSA 内核（其余 dtype/非对齐/blocksize≠256/skip_zeros 走纯 torch）。专用 `Lion4bit/SGD4bit/RMSprop4bit/Adagrad4bit/AdEMAMix4bit/Muon4bit` 仍是 fp32/256/对称二阶矩（与 bnb-cpu dev17 分支一致）。
- **统一 `optim_bits=4` 是运行时补丁**（stock bitsandbytes 0.50.2 不认识 4-bit 状态）；若已装自带 `functional.optimizer_update_4bit_blockwise` 的 bnb-cpu dev17+，`unified.install()` 自动跳过。补丁不覆盖 8bit/32bit 路径。
- **q3bit**：3-bit 稳定、2-bit 实验性（rel_err ≈ 0.51）；`BNB_Q3BIT_CLIP` 的 `torch.quantile` 分支未在 MUSA 上测过。
- **8bit 训练**：`Linear8bitLt` forward 已验证；`int8_double_quant` backward 数值未逐项对照（QLoRA 不用）。
- 8bit optimizer 只实现 adam/adamw/lamb/lion；`skip_zeros=True` 不支持（会 raise）。
- 需要预装 `torchada`；`torch_musa` 来自摩尔线程官方源。

## 文件

```
csrc_musa/
  bnb_musa_kernels.mu    v0.4.0 原生 MUSA 内核源码（7 个 C ABI 导出；ABI bnb_musa-native-0.4.0，二阶矩无符号码表）
  build.sh               mcc 构建脚本
bnb_musa/
  __init__.py            import 时 apply()（含 unified optim_bits=4 补丁）；挂 q3bit / q3_train / optim4bit / native；__version__="0.5.0"
  kernels.py             v0.1.0 musa 核注册（19 个）；v0.3.0 调 native.wrap_captured()
  native.py              v0.4.0 ctypes 桥 + 原生优先 wrapper；optimizer_available()（ABI 0.4.0 门控）、set_enabled()
  libbitsandbytes_musa.so  v0.4.0 预编译原生库（mcc 5.2.0，ABI bnb_musa-native-0.4.0）
  q3bit.py               v0.2.0 2/3-bit 量化 + GEMM + QuantLinear3bit/LoRA（v0.3 原生分派；v0.5.0 _Q3BaseLinearFn 省内存 autograd）
  q3_train.py            v0.5.0 q3 全参 LSQ 训练（QuantLinearTrainable / _Q3TrainLinearFn / replace_linears_q3_lsq）
  optim4bit/
    __init__.py          导出 AdamW4bit, Lion4bit, SGD4bit, RMSprop4bit, Adagrad4bit, AdEMAMix4bit, Muon4bit,
                         optimizer_update_4bit_blockwise_torch, make_qmap_{signed,unsigned}, unified
    kernels4bit.py       v0.4.0 纯 torch 通用 4-bit blockwise 更新（dev17 标量内核语义；6 个 optimizer id；unsigned v）
    adamw4bit.py         v0.4.0 AdamW4bit（blocksize 64..1024、fp32/bf16/fp16/fp64、unsigned v、原生分派）
    blockwise4bit.py     Lion4bit/SGD4bit/RMSprop4bit/Adagrad4bit/AdEMAMix4bit
    muon4bit.py          Muon4bit + zeropower_via_newtonschulz5
    unified.py           v0.4.0 optim_bits=4 统一 bnb.optim.* 补丁（Optimizer2State/Optimizer1State/AdEMAMix）
pyproject.toml
docs/
  dev18_bnb_musa.md / _EN.md                 v0.1.0 说明
  dev19_bnb_musa_v0.2.0.md / _EN.md          v0.2.0 说明（q3bit + optim4bit）
  dev20_bnb_musa_v0.3.0.md / _EN.md          v0.3.0 说明（原生 MUSA 内核）
  musa_dev1_bnb_musa_v0.4.0.md / _EN.md      v0.4.0（MUSA dev1）说明：dev17 4-bit 优化器迁移
tests/
  test_bnb_musa_{2..6}.py                     v0.1.0 测试脚本
  test_q3bit_musa.py, test_optim4bit_musa.py  v0.2.0 测试脚本
  bench_native_musa.py, compare_native_results.py, test_optim4bit_native.py   v0.3.0 原生对拍/bench
  test_v040_musa.py                           v0.4.0 MUSA 实机测试（矩阵/统一家族/原生 vs torch/速度）
  cpu_selftest_v040.py                        v0.4.0 CPU 自测（无需 MUSA、无需 dev17 参考）
  cpu_parity_v040.py                          v0.4.0 CPU 对拍（子进程加载 bnb-cpu dev17 原生内核）
results/
  bnb_musa_test{2..6}.out                     v0.1.0 原始输出
  bnb_musa_v020_q3bit_test.out, bnb_musa_v020_optim4bit_test.out   v0.2.0 原始输出
  bnb_musa_v030_native_compare.txt, bnb_musa_v030_optim_{torch,native}.log, bnb_musa_v030_bench_native.log  v0.3.0 原始输出
  bnb_musa_v040_musa_test.out, bnb_musa_v040_native_build.log      v0.4.0 原始输出
docs/dev20_bnb_musa_v0.3.0.md / _EN.md   v0.3.0 原生内核说明（原理/实测/限制）
```
