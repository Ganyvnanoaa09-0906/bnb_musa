# bnb_musa v0.4.0（MUSA dev1）— 从 bnb-cpu 迁来的 dev17 4-bit 优化器升级

> 2026-12-27 ｜ MTT S4000 实测 ｜ 状态：**v0.4.0 可用**（MUSA 端编号 dev1；`dev17` 是 CPU 端 bnb-cpu 的构建编号，这里是它的成果来源）

## TL;DR

这次只迁 bnb-cpu **设备无关**的成果：CPU 端 dev17 分支那批 4-bit 优化器升级。全部在 MTT S4000 上实测过：

1. **AdamW4bit 升级**（dev17 语义）
   - `blocksize` 可选 `64 / 128 / 256 / 512 / 1024`（默认 256）
   - 参数 dtype：`float32 / bfloat16 / float16 / float64`（计算统一 fp32，结果写回参数 dtype）
   - 二阶矩 v ≥ 0 改用 **16 级无符号码表** `code → code/15`（原来 16 级对称表只有 8 个正级）
2. **通用纯 torch 4-bit 更新核** `optimizer_update_4bit_blockwise_torch`：按 dev17 标量 C 内核语义实现 `adam / momentum / lion / rmsprop / adagrad / ademamix` 六个 optimizer id（256 块、fp32 标量常数、NaN 梯度、`skip_zeros`、零块码字）。
3. **统一 `bnb.optim.*` 类的 `optim_bits=4`**：对 stock bitsandbytes 0.50.2 打一个幂等运行时补丁，覆盖
   `Adam / AdamW / LAMB / SGD(momentum) / LARS / Lion / RMSprop / Adagrad / AdEMAMix`（含 `t_alpha`/`t_beta3` 调度）；`min_8bit_size` 小参数仍回退 fp32 状态；`optim_bits=8/32` 原样透传。
   - 状态：两状态 `ceil(n/2)×2 uint8 + ceil(n/256)×2 fp32` ⇒ **1.03125 B/param**；单状态家 0.516 B/param；AdEMAMix 1.547 B/param
4. **MUSA 原生内核同步更新**（`csrc_musa/bnb_musa_kernels.mu`）：二阶矩改成无符号 16 级码表（`q4_deq_v_elem` / `q4_requant_code_u`），ABI `bnb_musa-native-0.3.0 → bnb_musa-native-0.4.0`。
   - 原生优先：MUSA 设备 + fp32 参数 + blocksize 256 + n % 256 == 0 + `skip_zeros=False` 时走原生 kernel
   - 其余（bf16/fp16/fp64、其他 blocksize、非对齐 n、`skip_zeros=True`、n<256…）自动走纯 torch
   - **旧 v0.3.0 的 `.so`（旧码表）会被 ABI 检查拒绝并自动回退纯 torch**，不会算错

## 未迁移（本次范围之外）

| 项 | 原因 |
|---|---|
| AVX2 / AVX-512 / NEON / OpenMP CPU 内核、foreach 多张量 C 路径、`gemv_fp16w` | CPU 专属，MUSA 不可用 |
| bnb-cpu dev18 的 OpenCL 后端（`bitsandbytes.opencl`） | 另一条加速路线（iGPU），与 MUSA 无关 |
| 2-bit 权重 σ-Lloyd–Max / 混合精度研究脚本 | 研究代码（SD1.5 2-bit 仍是负结果），非库接口 |
| EFST（frozen-expert + expert LoRA） | 非本次“4-bit 优化器同步”范围 |
| 8-bit 优化器家族扩展（除 adam/adamw/lamb/lion 外）与 `skip_zeros=True` | stock bitsandbytes 0.50.2 的 MUSA 8-bit 补核未覆盖，维持 v0.3.0 现状 |

## 顺带修复了 bnb-cpu dev17 的原生 AVX2 AdEMAMix bug（CPU 端 commit `1543bb75`）

`csrc/cpu_ops.cpp` 的 `optimizer_4bit_blockwise_avx2`（2-state 向量路径）对 **AdEMAMix** 执行的是 Adam 式
`p + step_size * m / (sqrt(v) + c2*eps)`，**忽略了 `alpha` 和慢 EMA `s3`**（只有标量尾部的元素才走正确的
`opt_update_p`）。实测（dev17 工作树，AdEMAMix `optim_bits=4`）：`alpha=5` 与 `alpha=0` 的三步结果**逐位相同**。
bnb_musa 的纯 torch 与原生 MUSA 内核都实现**正确的** AdEMAMix 公式（与 dev17 标量内核 `opt_update_p` 一致）。

已在 bnb-cpu dev17 分支（`perf/4bit-avx2-optimizer` commit `1543bb75`）修复：向量路径对 `optimizer_id == ademamix`
改用标量 `opt_update_p` 公式 `p -= lr*((m/c1 + alpha*s3)/(sqrt(v)/c2 + eps))`，再按 `(1 - lr*wd)` 衰减；新增回归测试
`scripts/test/test_optimizer_4bit_ademamix_avx2.py`（AVX2 vs 标量 `BNB_CPU_NO_AVX2=1`：alpha=5/0/2、调度、奇/小 n、bf16、
AdamW/Lion 对拍；旧 DLL 上 5 项 FAIL，修复后全 PASS）。dev17 的 4-bit 测试套件（optim_bits / cpu / 1state / dtype / blocksize /
foreach / ademamix_avx2）在重建后的 DLL 上全部通过。修复后本仓库的 CPU 对拍（`cpu_parity_v040.py`）里 AdEMAMix 用回
n=4096 的完整 AVX2 路径，仍 **42/42** 通过（状态码一致）。

## 用法

```python
import bnb_musa                          # 自动注册 MUSA 核 + 安装 optim_bits=4 补丁
import torch, bitsandbytes as bnb
from bnb_musa.optim4bit import AdamW4bit, BLOCK_SIZES

# 1) dedicated class (dev17): blocksize x dtype matrix
opt = AdamW4bit(model.parameters(), lr=1e-4, weight_decay=0.01, blocksize=128)

# 2) unified bnb.optim classes with 4-bit state
opt = bnb.optim.AdamW(model.parameters(), lr=1e-3, optim_bits=4, min_8bit_size=1)
opt = bnb.optim.Lion(model.parameters(), lr=1e-4, optim_bits=4, min_8bit_size=1)
opt = bnb.optim.AdEMAMix(model.parameters(), lr=1e-3, optim_bits=4, alpha=5.0)

# 3) low-level (same arg order as the fork's optimizer_update_4bit_blockwise)
from bnb_musa.optim4bit import make_qmap_signed, make_qmap_unsigned, optimizer_update_4bit_blockwise_torch
```

> 记得先 `import bnb_musa` 再 `import bitsandbytes`（v0.1.0 起的要求，未变）。
> 原生/纯 torch 切换：`BNB_MUSA_NATIVE=0`（环境变量），或运行时 `bnb_musa.native.set_enabled(False)`。

## 实测（MTT S4000：torch 2.11.0.post1 + torch_musa 2.11.0.post1 / MUSA 5.2.0 + torchada 0.1.122 + bitsandbytes 0.50.2 + Python 3.10.12）

运行 `tests/test_v040_musa.py`（原始输出 `results/bnb_musa_v040_musa_test.out`）：

| 测试 | 结果 |
|---|---|
| 原生库 ABI | `bnb_musa-native-0.4.0` 加载成功（重新 mcc 编译，见 `results/bnb_musa_v040_native_build.log`） |
| AdamW4bit blocksize(5) × dtype(4) 矩阵（n=4096，3 步） | 20/20 PASS（有限、状态在 musa、状态字节数符合预期） |
| AdamW4bit 非对齐 n=1000 / 4097 | PASS（纯 torch 路径） |
| 原生 AdamW4bit vs 纯 torch（n=8192，4 步） | **状态码 0 个 nibble 不同**；absmax 相对差 ≤ 1.3e-7；p 最大绝对差 2.38e-7 |
| 统一 `optim_bits=4` 十组（9 家族 + AdEMAMix 调度，n=8192，4 步） | 全部 PASS；状态形状符合 dev17 契约；字节数 1.031 / 0.516 / 1.547 B/param |
| `AdamW(optim_bits=4)` vs `AdamW4bit` | 完全逐位一致（同一 n=8192，4 步） |
| 统一各类 native vs torch（AdamW/Adam/SGD/Lion/RMSprop/Adagrad/AdEMAMix） | p 最大绝对差 ≤ 4.77e-7（Lion 为 0） |
| 回退路径 | 小参数保持 fp32 状态；bf16 / n=8195 走纯 torch 正常；`optim_bits=8` 行为不变 |
| 速度（AdamW4bit，n=1,048,576） | native **0.459 ms/step** vs torch **2.207 ms/step** ⇒ **4.81×** |

## CPU 对拍（本机，与 bnb-cpu dev17 原生内核逐码比较）

- `tests/cpu_parity_v040.py`：**42/42 通过**。覆盖：AdamW4bit 5 blocksize × 4 dtype、n=300/1000/4097 非对齐、统一 9 家族、
  AdamW 的 bf16/fp16/fp64、`min_8bit_size` 默认/回退、AdEMAMix 调度、n=4097。判据：状态码一致（全部 42 组里只有
  2 处单 nibble 的 ±1 tie-flip，来自 1-ulp absmax 差异）；absmax/参数在 1-ulp 容差内。
- `tests/cpu_selftest_v040.py`：全 PASS（矩阵、全家族状态布局、AdamW(4)==AdamW4bit、`skip_zeros`、
  非有限梯度、`optim_bits=8/32` 不受影响、`install()/uninstall()` 幂等）。
- 与 dev17 原生 AVX2 内核的 1-ulp 差异来自 CPU 编译器的 FMA 收缩/结合顺序，不是语义差异；状态码一致。

## 原理 / 文件

```
bnb_musa/optim4bit/kernels4bit.py   新增：纯 torch 通用 4-bit blockwise 更新（6 个 optimizer id；256 块；fp32 标量常数；
                                   无符号 v 码表；NaN / skip_zeros / 零块码字；blocksize 参数；device-agnostic）
bnb_musa/optim4bit/adamw4bit.py    升级：BLOCK_SIZES、dtype 校验、unsigned v、device-aware；_musa_try 原生分派（ABI 0.4.0）
bnb_musa/optim4bit/unified.py      新增：install()/uninstall()；Optimizer2State / Optimizer1State / AdEMAMix 的
                                   optim_bits=4 运行时补丁；_native_4bit_try 原生优先
bnb_musa/optim4bit/__init__.py     导出新 API
bnb_musa/__init__.py               __version__ = 0.4.0；apply() 里安装 unified 补丁
bnb_musa/native.py                 optimizer_available()（ABI 0.4.0 门控）、set_enabled()、原生调用 ABI 检查
csrc_musa/bnb_musa_kernels.mu      二阶矩改无符号 16 级码表（q4_deq_v_elem / q4_requant_code_u）；ABI → 0.4.0
tests/test_v040_musa.py             MUSA 实机测试脚本
tests/cpu_parity_v040.py            与 bnb-cpu dev17 原生内核的 CPU 对拍（子进程加载 dev17 参考）
tests/cpu_selftest_v040.py          不依赖参考的 CPU 自测
results/bnb_musa_v040_*.log|out     原始输出
```

### 关键语义（与 dev17 标量内核对齐）

- 4-bit 打包：`state = ceil(n/2) uint8`，高 nibble = 偶数下标；`absmax = ceil(n/BS) fp32`
- 一阶矩 m / 慢 EMA s3：16 级对称码表 `qmap1[c] = c*2/15 - 1`（全零块写 code 8）
- 二阶矩 v ≥ 0：16 级无符号码表 `qmap2[c] = c/15`；非零块 code 范围 1..15（0 保留给全零块）
- 块 absmax = max|新状态|（NaN 按 0 计），重定量 `rint((s/am + 1)*7.5)`（对称）/ `rint(s/am*15)`（无符号），clamp 到合法码
- 2-state（adam/ademamix）：非有限梯度让 p 不动、两状态清零；1-state（momentum/lion/rmsprop/adagrad）：`skip_zeros=True` 时 g==0 的元素状态与参数都不动
- 衰减：Adam/AdEMAMix 在更新后乘 `(1 - lr*wd)`；Lion 先衰减 p 再减 `lr*sign(interp)`；momentum/rmsprop/adagrad 把 `p*wd` 加进梯度（与 dev17 内核一致）

## 限制 / 注意

- 原生 4-bit 优化器路径仅 fp32 + n%256==0 + blocksize 256 + `skip_zeros=False`；其他情况纯 torch（正确但慢，见上表 speed）。
- 统一 `optim_bits=4` 是**运行时补丁**（stock bitsandbytes 0.50.2 不认识 4-bit 状态）。若所在环境里的 bitsandbytes
  已自带 `functional.optimizer_update_4bit_blockwise`（bnb-cpu dev17+），`unified.install()` 会自动跳过（返回 False）。
- 统一补丁只改 `Optimizer2State` / `Optimizer1State` / `AdEMAMix`；`Paged*` 类继承这些方法，同样获得 4-bit 状态（未在 MUSA 上逐项验证 paged 行为）。
- 专用 `Lion4bit` / `SGD4bit` / `RMSprop4bit` / `Adagrad4bit` / `AdEMAMix4bit` / `Muon4bit` 仍是 dev15/dev16 契约（fp32、blocksize 256、对称二阶矩），与 bnb-cpu dev17 分支上它们未被升级一致。
- 原生 MUSA 内核的 4-bit 优化器按 fp32 标量运算实现，与纯 torch 的差异在 1-ulp 级别（实测状态码完全一致）。
- 2-bit σ-Lloyd–Max、EFST、8-bit 家族扩展（除 adam/adamw/lamb/lion 外）与 `skip_zeros=True` 的 8-bit 行为维持 v0.3.0 现状，本次未动。
- 验证环境：MTT S4000 + torch 2.11.0.post1 + torch_musa 2.11.0.post1 + torchada 0.1.122 + bitsandbytes 0.50.2 + Python 3.10；
  其他组合未测。重新构建原生库：`cd csrc_musa && bash build.sh`（产物写到 `../bnb_musa/libbitsandbytes_musa.so`）。
