# dev18：bnb_musa — 让 bitsandbytes 跑在摩尔线程 MUSA 上

> 2026-12-22 ｜ MTT S4000 实测 ｜ 状态：**v0.1 可用**

## TL;DR

`bnb_musa` 是一个补丁包：`import bnb_musa` 之后，bitsandbytes 0.50.2 的
**4bit（nf4/fp4 + double quant）Linear4bit、8bit（LLM.int8）Linear8bitLt、
8bit 优化器（Adam8bit/AdamW8bit/Lion8bit/Adam32bit）、HF `BitsAndBytesConfig` 加载、
PEFT LoRA（QLoRA）训练** 全部能在 MUSA 设备上跑。

## 根因：之前为什么失败

| 现象 | 原因 |
|---|---|
| 不 import torchada 直接 `import bitsandbytes` → `AttributeError: module 'torch._C' has no attribute '_cuda_getCurrentRawStream'` | `torch.cuda.is_available()` 被 torch_musa/torchada 报告为 True → bnb 去 import `backends/cuda/ops.py`，该文件顶层引用了 CUDA 专属的 stream 获取函数（torchada 导入后会补别名） |
| import torchada 后能用 bnb 但一调用 `quantize_4bit` / `int8_vectorwise_quant` 就 `RuntimeError: Method 'cquantize_blockwise_...' not available in CPU-only version of bitsandbytes` | `torchada` 把 `torch.library` 里 `"CUDA"` 的 dispatch key 映射到 `PrivateUse1`（musa 的 dispatch key），所以 bnb 的 CUDA 核被挂上去了；但 `torch.version.cuda = None` → `cextension` 选到 `libbitsandbytes_cpu.so`（CPU-only native 库，缺这些 CUDA 函数） |
| 手动设 `torch.version.cuda='12.4'` 逼它加载 `libbitsandbytes_cuda124.so` | 没有 CUDA runtime：`libcudart.so.12: cannot open shared object file` |

结论：**不能走 cuda native 库那条路；要提供 MUSA 可用的纯 PyTorch 核。**

## 做法

1. `bnb_musa/kernels.py` 读取 `bitsandbytes/backends/default/ops.py` 的源码（里面 12 个函数都用
   `@register_kernel(..., "default")` 装饰、`def _` 同名覆盖；直接 import 只能拿到最后一个），
   把源码里的 `torch.compile(` 禁掉、换掉相对 import，用一个"捕获式"的 `register_kernel`
   重新 `exec` → 拿到**全部**纯 PyTorch 实现函数对象。
2. 用 `torch.library.Library("bitsandbytes", "IMPL").impl(name, fn, "PrivateUse1", allow_override=True)`
   把这些函数**覆盖注册**到 musa 的 `PrivateUse1` dispatch key 上。
   （普通 `torch.library.register_kernel(..., "musa")` 会被拒绝：
   "already a kernel registered from python overriding ... for PrivateUse1 dispatch key"。）
3. 补齐 `default` 后端没有的 6 个核：
   - `dequantize_4bit.out` / `dequantize_blockwise.out` / `gemv_4bit.out`（out= 变体，包一层 copy_）
   - `int8_vectorwise_dequant`（`A * stats * 1/127`，同 `_ops.py` 的 default）
   - `int8_double_quant`（行/列 absmax 量化 + outlier 列置零抑制）
   - `optimizer_update_8bit_blockwise`（blockwise-256 量化状态的 Adam/AdamW/LAMB/Lion 更新）
4. `bnb.supported_torch_devices` 加入 `"musa"`；`import bnb_musa` 时自动先 `import torchada`、
   再 `import bitsandbytes`，然后 apply（幂等）。

共注册 **19** 个 musa 核（captured 13 + extra 6），0 失败。

## 实测（MTT S4000：torch 2.11.0.post1 + torch_musa 2.11.0.post1 / MUSA 5.2.0 + torchada 0.1.122 + bnb 0.50.2 + py3.10）

| 测试 | 结果 |
|---|---|
| `quantize_4bit/dequantize_4bit` nf4/fp4 × compress_statistics T/F（256×256 bf16） | 全 OK；重建相对误差 **nf4 ≈ 0.092**、**fp4 ≈ 0.123** |
| `bnb.nn.Linear4bit` forward（nf4/fp4 × double-quant T/F；256→128 bf16） | 全 OK；vs fp32 反量化参考误差 **0.0021~0.0023**（bf16 舍入量级），输出 finite |
| `Linear4bit` backward（对输入 x 的梯度） | OK；与 fp32 autograd 参考 **cos = 1.00000**，相对误差 **0.0028** |
| 1024×1024 nf4 forward（bf16，batch 2） | ≈ **1.6 ms/次**，误差 0.0022 |
| 3D 输入 + bias=None（fp4 fp16） | OK |
| `bnb.nn.Linear8bitLt` forward（has_fp16_weights=False / True） | 全 OK；相对 dequant-fp32 参考误差 **0.0062 / 0.0069** |
| `bnb.optim.Adam8bit`（5 步 vs `torch.optim.AdamW`，256×256） | 每步 **rel_diff = 0.0000** |
| `Adam32bit` / `AdamW8bit` / `Lion8bit` | OK |
| PEFT 0.21.3 LoRA 套在 2 个 bnb `Linear4bit` 上 | OK；4 个 LoRA 张量（6,144 参数）可训练，3 步 loss/grad 正常 |
| HF transformers 5.13 tiny Llama（hidden 128，2 层）`load_in_4bit`（nf4+double quant+bf16 compute） | OK；14 个 `Linear4bit`；loss 5.537，backward 后 lm_head grad finite |
| HF tiny Llama + PEFT LoRA（r=8，q_proj/v_proj，gradient_checkpointing） | OK；trainable **8 张量 / 8,192 参数**；2 步 loss **5.6222 → 5.5372**，grad_norm 1.06 → 0.88 |
| HF `load_in_8bit` | OK；loss 5.6648，模块为 `Linear8bitLt` |

原始输出见 `bnb_musa/results/bnb_musa_test{2..6}.out`。

## 用法

```python
import bnb_musa          # ← 必须第一个 import（它自动 import torchada → bitsandbytes → 注册核）
import torch, bitsandbytes as bnb
from transformers import BitsAndBytesConfig, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

lin = bnb.nn.Linear4bit(1024, 1024, compute_dtype=torch.bfloat16, quant_type="nf4").to("musa")
```

- pip 安装后直接 `import bnb_musa`（不需要手写 sys.path）；未装包时
  `sys.path.insert(0, "/root/autodl-tmp")` 也可。
- ⚠️ **不要先 `import bitsandbytes` / `import peft`**：没有 torchada 打补丁时，它们在 import 期就会报
  `torch._C has no attribute '_cuda_getCurrentRawStream'`。先 `import bnb_musa` 即可。
- `import torchada` 会打印几行 INFO 日志，正常。

## 限制（如实）

- **性能**：4bit forward 是"整块反量化 + F.linear"的纯 torch 路径，没有 fused kernel；小层/小模型
  与 QLoRA 训练可用，大模型推理明显慢于 CUDA 版。`torch.compile` 已禁用（eager 执行）。
- **绑定版本**：按 bitsandbytes 0.50.2 的 `backends/default/ops.py` 源码捕获；换 bnb 版本要重新适配。
- **8bit 训练**：`Linear8bitLt` forward（含 outlier 混合精度路径）已验证；
  `int8_double_quant` 的 backward 路径数值未逐项对照（QLoRA 不用它）。
- **8bit 优化器**：只实现 adam / adamw / lamb(同 adam 语义) / lion；`skip_zeros=True` 未实现（会 raise）。
- 需要预装 `torchada`（官方路线）；`torch_musa` 来自摩尔线程官方源，不能从 PyPI 拿到。
- 这是"能用"的 fallback 实现，不是 CUDA 级性能优化。

## 文件

```
bnb_musa/__init__.py      import 时自动 apply()（幂等）
bnb_musa/kernels.py       捕获 default 核 + 补缺核 + 覆盖注册到 PrivateUse1
docs/dev18_bnb_musa.md    本文（中）
docs/dev18_bnb_musa_EN.md 英文版
tests/test_bnb_musa_*.py  test2~6 测试脚本（4bit / grad / optim / PEFT / HF QLoRA）
bnb_musa/results/         MTT 实测原始输出
```
