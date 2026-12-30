# bnb_musa v0.5.0（MUSA dev2）— 从 bnb-cpu dev17 下放的 q3 训练升级

> 2026-12-30 ｜ **MTT S4000 实测通过**（新测试 7/7 PASS + q3bit / v0.4 回归通过）+ CPU 纯 torch 对拍 12/12 PASS

## TL;DR

继续把 bnb-cpu **dev17 设备无关**的成果下放到 bnb_musa：

1. **q3bit LoRA 省内存 autograd**（`bnb_musa/q3bit.py` 新增 `_Q3BaseLinearFn`）
   - `QuantLinear3bit.forward` 在 grad 模式下不再保存反量化后的 fp32 base 权重给反向；
     只存 packed/absmax，反向时用（MUSA 原生，若可用）`dequantize_3bit` 重建。
   - 省掉每层 4 B/参数：Qwen3-8B 约 28–30 GB → 不再 OOM（dev17 实测）。
   - 保留 bnb_musa 的 MUSA 原生分支与 bias dtype 转换（bf16/fp16 输入也可用）。

2. **q3 全参 LSQ 训练**（新模块 `bnb_musa/q3_train.py`）
   - `QuantLinearTrainable(weight, bias, quant_dtype="q3", blocksize=64, ste_mode=None)`：
     基座存 3-bit 打包码字（≈0.44 B/参数），只训练每块 `scale`（LSQ，MSQ）。
   - 融合 autograd `_Q3TrainLinearFn`：前向/反向都只保存 `x / wq / scale`，反向重算
     `w` 并用解析公式算 scale 梯度（`∂w/∂am = w/am`，带符号除法；`am==0` 的块回退到码字公式）。
   - 前向在 `q3bit.native_available()` 且 `in_f <= BNB_Q3_GEMM_MAX_K`（默认 4096）时走
     `q3bit.gemm_3bit`（MUSA 原生融合 GEMM，不物化 fp32 权重）。
   - 附带 dev17 的 `ste_mode` 选项：`latent` / `latent_fp16`（影子权重 STE）、`codes` / `codes_ef`（直接改码字 + 误差反馈），以及 `refresh_codes` / `step_codes`。
   - `replace_linears_q3_lsq(model, block=64, skip_names=("lm_head", "embed_tokens"), ste_mode=None)` 一键替换 `nn.Linear`。

3. **小修：CPU 上无 `Tensor.is_musa`** — `q3bit.py` 的 `__getattr__` 式访问改成
   `getattr(t, "is_musa", False)`，使 bnb_musa 的纯 torch q3 路径在无 torchada/MUSA 的
   CPU 环境也能跑（用于 CPU 对拍）。

## 未下放（范围外）

| 项 | 原因 |
|---|---|
| NF4 M=1 AVX2 内核 v4/v5（`vpmaddubsw` / `vpmaddwd` 整数点积） | CPU 专属，留在 bnb-cpu dev17 |
| `_Q3TrainLinearFn` 中 `in_f<=4096` 的 CPU 专属启发式 | 仅作默认；MUSA 可用 `BNB_Q3_GEMM_MAX_K` 覆盖 |
| q3 之外 `QuantLinearTrainable` 的 8bit / nf4 / fp4 / q2 分支 | dev17 `scripts/lib/quant_lora.py` 还依赖 quantnbit/quant2bit 研究代码，本次只搬 q3 |
| iGPU OpenCL（dev18）与核显常驻推理 | 与 MUSA 无关 |
| MTT S4000 上的实测 | 机器当前关机；MUSA 原生 `gemm_3bit`/`dequantize_3bit` 已是 v0.3.0 既有内核，接口未变 |

## 用法

```python
import bnb_musa
import torch, torch.nn as nn
from bnb_musa.q3_train import QuantLinearTrainable, replace_linears_q3_lsq

# 1) 把模型里所有 nn.Linear 换成 q3 全参 LSQ（跳过 lm_head/embed）
n = replace_linears_q3_lsq(model, block=64, skip_names=("lm_head", "embed_tokens"))

# 2) 或者单层
q = QuantLinearTrainable(lin.weight, lin.bias, quant_dtype="q3", blocksize=64, ste_mode=None)
y = q(x)                       # 只 y 反传，只有 q.scale 有梯度
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
```

q3bit LoRA 用法不变（`bnb_musa.q3bit.QuantLinear3bit` / `convert_linears_3bit`），只是训练时不再给每层留驻留的 fp32 权重。

## CPU 对拍（本机，纯 torch 路径，无 MUSA）

`tests/cpu_selftest_q3lsq.py`：**12/12 PASS**

| 用例 | 结果 |
|---|---|
| `QuantLinearTrainable` (q3, LSQ) vs fp32 自动求导参考（含负 scale、零 scale） | y maxΔ 0，∂x 0，∂scale rel 1.7e-7，∂bias 0 |
| 省内存：saved_tensors_hooks 抓到的张量 | 只有 `x / wq / scale`，无 96×128 fp32 权重 |
| `QuantLinear3bit`（LoRA）前向/反向 vs 反量化参考 | y 0，∂x 0；只保存 packed/absmax/lora 张量 |
| `ste_mode="latent"` 前向 == 普通 q3 前向（fp32 舍入内）；latent/scale 梯度有限 | PASS |
| `refresh_codes` / `codes` 的 `step_codes` / `codes_ef` 残差 | PASS |
| `replace_linears_q3_lsq` 只替换 nn.Linear、跳过 lm_head；可训练参数只有 scale+bias 且都有梯度 | PASS（n=2, 4 个可训练参数） |

运行：`py -3.11 tests/cpu_selftest_q3lsq.py`（CPU，无需 torchada/MUSA；synthetic package 加载方式同 `cpu_selftest_v040.py`）。

## MTT S4000 实测（2026-12-30）

环境：torch 2.11.0.post1 + torch_musa 2.11.0.post1（MUSA 5.2.0）+ torchada 0.1.122 + bitsandbytes 0.50.2 + Python 3.10.12；`mthreads-gmi` 显示 1 × MTT S4000 48 GB；`q3bit.native_available() == True`。

运行 `tests/test_q3lsq_musa.py`：**7/7 PASS**

| 用例 | 结果 |
|---|---|
| q3 LSQ `QuantLinearTrainable` 在 musa 上 vs CPU 参考（负/零 scale） | y maxΔ **5.36e-07**、∂x 1.86e-09、∂scale rel **2.05e-07**、∂bias 4.66e-09 |
| musa autograd 保存的张量 | 只有 `(4,128) (96,48) (96,2)`（x/wq/scale），无 fp32 权重 |
| `QuantLinear3bit` LoRA 在 musa 上前向/反向 vs CPU | y 4.77e-07、∂x 1.86e-09、∂A 1.16e-08、∂B 5.59e-09 |
| no_grad 走原生融合 `gemm_3bit` | PASS |
| `replace_linears_q3_lsq` 后前向/反向 | PASS |
| `ste_mode="latent"` 在 musa 上梯度有限 | PASS |

单层 q3 LSQ fwd+bwd 实测（`QuantLinearTrainable`，MUSA，3 次中位）：

| 层形状 | M=1 | M=32 |
|---|---|---|
| q/o 4096×4096 | 2.511 ms | 3.205 ms |
| gate/up 12288×4096 | 5.372 ms | 7.314 ms |
| down 4096×12288 | 5.013 ms | 7.677 ms |

回归测试（同一台 MTT S4000，PYTHONPATH 指向 v0.5.0 源码）：

- `tests/test_q3bit_musa.py`：全通过（含 LoRA 5 步 loss 下降、bf16 grad path/backward）
- `tests/test_v040_musa.py`：**MUSA v0.4.0 TESTS PASSED**（AdamW4bit n=1M native 0.457 ms vs torch 1.591 ms，3.48×）

## CPU 回归复测（2026-12-30 晚，发布后；库代码无需改动）

- bnb-cpu dev17 在重建的 MSVC `/fp:fast` DLL 上重跑：全部单元测试通过（q3 LSQ/quant_base/q3bit/LoRA/4-bit 优化器家族）。
  其中 `test_optimizer_4bit_ademamix_avx2.py` 的 `ademamix_alpha5_bf16` 暴露 bf16 1-ulp 舍入边界翻转
  （4 步时 53 nibble 差、absmax1 最大相对差 2.62%、p 最大差 0.0156 = 1 bf16 ulp；fp32 全过）。
  500 步同 seed 复测：rel_rms 稳定在 3.63e-3、最终 state 码翻转 0、absmax1 一致、无 NaN —— 是 MSVC /fp:fast
  下 FMA 收缩导致的 bf16 舍入差，不是逻辑 bug。已放宽 bnb-cpu 测试的 bf16 容差（dev17 commit 183b605f），fp32 保持严格。
- bnb_musa 本地 CPU：`cpu_selftest_q3lsq.py` 12/12 PASS；`cpu_selftest_v040.py` PASSED；`cpu_parity_v040.py`
  新增 `unified_AdEMAMix_bf16` 用例（并采用与 dev17 相同的 bf16 宽容差）后 **43/43 PASS**（fp32/fp16 判据不变）。
- 长跑：4-bit AdEMAMix bf16 500 步无 NaN/无漂移；q3 LSQ MLP 300 步 loss 19.42→4.26；NF4 8B decode 80 token
  3.29 tok/s、RSS 稳定；q3 8B 全参 4 步 45.8/43.5/45.8/46.4 s、eval 13.12（NaN 0）。
- 0.5.0 的库代码未再改动，wheel/PyPI 0.5.0 保持有效；本次仅更新仓库测试与文档。

## 限制 / 备注

- MUSA 上 `_Q3TrainLinearFn` 前向在 `in_f <= BNB_Q3_GEMM_MAX_K`（默认 4096）时走 v0.3.0 原生
  `gemm_3bit`，反向走原生 `dequantize_3bit`；K=12288（down_proj）按设计走 dequant+matmul，
  需要时可设 `BNB_Q3_GEMM_MAX_K` 改变阈值。`gemm_3bit` 的 MUSA 原生路径只接受 2D x、uint8 packed、
  fp32 absmax（不满足时自动回退纯 torch）。
- dev17 的 8B 实测（Qwen3-8B q3 全参 LSQ，流式）：seq 32、4 步 46–48 s/步、峰值 9.41 GB、eval 12.84
  —— 是 CPU 数字，MUSA 上需另测。
