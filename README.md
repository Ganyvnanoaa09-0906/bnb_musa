# bnb_musa — 让 bitsandbytes 在摩尔线程 MUSA 上跑起来

> 状态：**v0.1 可用**（2026-12-22，MTT S4000 实测通过）
> 环境：torch 2.11.0.post1 + torch_musa 2.11.0.post1（MUSA 5.2.0）+ torchada 0.1.122 + bitsandbytes 0.50.2 + Python 3.10

## 一句话

`import bnb_musa` → 自动 `import torchada`、`import bitsandbytes`，并把 bitsandbytes 自带的
纯 PyTorch 量化核注册到 MUSA 设备。之后 `bnb.nn.Linear4bit` / `Linear8bitLt` / `bnb.optim.*`
（8bit 优化器）/ HF `BitsAndBytesConfig` + PEFT QLoRA 全部可用。

## 用法

```python
import sys
sys.path.insert(0, "/root/autodl-tmp")   # bnb_musa 所在目录（本机已放好）

import bnb_musa                          # ← 必须第一个 import（会先 import torchada + bitsandbytes）
# 之后正常写：
import torch, bitsandbytes as bnb
from transformers import BitsAndBytesConfig, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

lin = bnb.nn.Linear4bit(1024, 1024, compute_dtype=torch.bfloat16, quant_type="nf4").to("musa")
```

⚠️ 注意：
- 不要先 `import bitsandbytes`（没有 torchada 时它在 import 时就会报
  `torch._C has no attribute _cuda_getCurrentRawStream`）。
- 不要直接 `import peft`（它也可能触发上面的错误）；先 `import bnb_musa` 即可。
- `google/protobuf` 的 "mate not installed" 之类警告与本库无关，可忽略。

## 实测结果（MTT S4000，2026-12-22）

| 测试 | 结果 |
|---|---|
| `quantize_4bit/dequantize_4bit` nf4/fp4 × compress_statistics T/F | 全 OK；重建相对误差 nf4 ≈ 0.092、fp4 ≈ 0.123（bf16 输入，符合 4bit 预期） |
| `bnb.nn.Linear4bit` forward（nf4/fp4 × double-quant T/F） | 全 OK；相对 fp32 参考误差 ≈ 0.0021~0.0023（bf16 舍入量级），finite |
| `Linear4bit` backward（对输入 x 的梯度） | OK；与 fp32 autograd 参考 cos=1.00000，相对误差 0.0028（bf16） |
| 1024×1024 nf4 forward（bf16, batch 2） | ≈ 1.6 ms/次，误差 0.0022 |
| 3D 输入 + bias=None（fp4, fp16） | OK |
| `bnb.nn.Linear8bitLt` forward（has_fp16_weights=False/True） | 全 OK；相对 dequant-fp32 参考误差 0.0062 / 0.0069 |
| `bnb.optim.Adam8bit`（5 步 vs torch.optim.AdamW） | 全 OK；rel_diff = 0.0000（每步一致） |
| `Adam32bit` / `AdamW8bit` / `Lion8bit` | OK |
| PEFT LoRA（玩具 MLP，两个 Linear4bit 层） | OK；4 个 LoRA 张量可训练、3 步 loss/grad 正常 |
| HF tiny Llama 4bit `from_pretrained`（BitsAndBytesConfig） | OK；loss 5.537，backward 后 lm_head grad finite；14 个 Linear4bit 层 |
| HF tiny Llama + PEFT LoRA（r=8, q_proj/v_proj, gradient_checkpointing） | OK；trainable 8 张量 / 8,192 参数；2 步 loss 5.6222 → 5.5372 |
| HF `load_in_8bit` | OK；loss 5.6648，Linear8bitLt 模块 |

完整输出见 `results/bnb_musa_test{2..6}.out`。

## 原理（为什么之前失败 & 我们改了什么）

1. torch_musa 把设备注册为 `PrivateUse1`，device type 名字是 `"musa"`；`torch.cuda.is_available()` 被
   torchada 改成 True。
2. `torchada` 的补丁会把 `torch.library` 里 `"CUDA"` 的 dispatch 映射到 `PrivateUse1` →
   `import bitsandbytes` 后 bnb 的 **CUDA 核**（`backends/cuda/ops.py`）被挂到了 PrivateUse1；
   但 `torch.version.cuda = None` → cextension 选到 `libbitsandbytes_cpu.so`（CPU-only native lib），
   所以一调用就 `Method 'cquantize_blockwise_fp32_nf4' not available in CPU-only version of bitsandbytes`。
3. 修复：`bnb_musa/kernels.py` 读取 bnb `backends/default/ops.py` 源码、用捕获式
   `register_kernel` 重新 exec 拿到全部纯 PyTorch 实现，再通过
   `torch.library.Library("bitsandbytes", "IMPL").impl(name, fn, "PrivateUse1", allow_override=True)`
   覆盖掉 torchada 映射过来的 CUDA 核（普通 `register_kernel(..., "musa")` 会被拒绝：PrivateUse1 已被占用）。
4. 另外补齐 default 后端没有的核：
   - `dequantize_4bit.out` / `dequantize_blockwise.out` / `gemv_4bit.out`（out= 变体）
   - `int8_vectorwise_dequant`（A * stats * 1/127）
   - `int8_double_quant`（行/列 absmax 量化 + outlier 抑制）
   - `optimizer_update_8bit_blockwise`（blockwise 256 量化状态的 Adam/AdamW/LAMB/Lion 更新）
5. `bnb.supported_torch_devices` 加入 `"musa"`。

共注册 **19 个** musa 核（captured 13 + extra 6），0 失败。

## 限制 / 注意

- **性能**：4bit 的 forward 走 "dequantize 整块权重 + F.linear"（纯 torch），没有 CUDA fused kernel 快；
  小层/小模型验证和 QLoRA 训练没问题，大模型推理会明显慢于 CUDA 版。`torch.compile` 被禁用（eager）。
- **依赖闭包**：按 0.50.2 的 `backends/default/ops.py` 源码捕获函数实现，其他 bnb 版本 API 若变需重新适配。
- **8bit 训练**：`Linear8bitLt` 的 forward（含 outlier 混合精度路径）已验证；`int8_double_quant`
  的 backward 路径数值没有逐项对照（QLoRA 不用它）。
- optimizer 8bit 只实现 adam/adamw/lamb(同 adam)/lion；`skip_zeros=True` 不支持（会 raise）。
- 本实现只做 forward+backward 数值正确的 fallback，不做 CUDA 级性能优化。
- 需要系统里已经装好 `torchada`（官方路线）；没有 torchada 时 `import bnb_musa` 会明确报错。

## 文件

```
bnb_musa/
  __init__.py          import 时自动 apply()
  kernels.py           捕获 default 核 + 补缺核 + 注册到 PrivateUse1
  README.md
  results/             MTT 实测输出（test2~test6）
  tests/               测试脚本副本
```

## 远程位置（MTT 实例）

```
/root/autodl-tmp/bnb_musa/        包目录（sys.path 里加 /root/autodl-tmp 即可 import bnb_musa）
/root/autodl-tmp/_tiny_llama/     HF 测试用的小 Llama
/root/autodl-tmp/_bnb_musa_test*.py  测试脚本
/root/autodl-tmp/bnb_musa_test*.out  输出
```
