# bnb_musa v0.5.0（MUSA dev2）— 从 bnb-cpu dev17 下放的 q3 训练升级

> 2026-12-30 ｜ CPU 纯 torch 对拍通过（MTT S4000 当前关机，未在 MUSA 设备上复测）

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

## 限制 / 备注

- MUSA 设备上的数值/速度本次**未复测**（MTT S4000 关机）：`_Q3TrainLinearFn` 在 MUSA 上会优先走
  v0.3.0 的原生 `gemm_3bit`（前向）与 `dequantize_3bit`（反向）；`gemm_3bit` 的 MUSA 原生路径只接受
  2D x、uint8 packed、fp32 absmax（不满足时自动回退纯 torch）。开机后可按 dev17 的
  `scripts/test/test_quant_base_q3_ste_unit.py` 思路在 `musa` 张量上补一轮对拍。
- dev17 的 8B 实测（Qwen3-8B q3 全参 LSQ，流式）：seq 32、4 步 46–48 s/步、峰值 9.41 GB、eval 12.84
  —— 是 CPU 数字，MUSA 上需另测。
