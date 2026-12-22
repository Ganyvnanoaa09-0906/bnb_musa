# dev19：bnb_musa v0.2.0 — MUSA 上的 2/3-bit 量化与 4-bit 优化器

> 2026-12-22 ｜ MTT S4000 实测 ｜ 状态：**v0.2.0**（在 v0.1.0 的 4bit/8bit/QLoRA 基础上新增）

## TL;DR

v0.2.0 把 bitsandbytes-CPU fork 里「本身属于量化、已经成熟」的两块迁到了 bnb_musa：

1. **`bnb_musa.q3bit`** — 2/3-bit blockwise 量化（`pack_3bit/unpack_3bit`、`quantize_3bit/2bit`、
   `dequantize_3bit/2bit`、`gemm_3bit`、`gemm_3bit_transposed`、`QuantLinear3bit`、`convert_linears_3bit`）。
   在 MUSA 上强制走**纯 torch 路径**（`native_available() == False`，不碰 CPU native 符号）。
2. **`bnb_musa.optim4bit`** — 4-bit blockwise 优化器家族：`AdamW4bit`、`Lion4bit`、`SGD4bit`、
   `RMSprop4bit`、`Adagrad4bit`、`AdEMAMix4bit`、`Muon4bit`（+ `zeropower_via_newtonschulz5`），
   全部 device-aware、纯 torch，状态张量都在 `musa` 上。

## 用法

```python
import bnb_musa                                 # 必须第一个 import（torchada → bitsandbytes → 注册核）
import torch, torch.nn as nn

from bnb_musa import q3bit
lin = nn.Linear(256, 128, bias=True).to("musa")
ql = q3bit.QuantLinear3bit.from_linear(lin, block=64, lora_r=8, lora_alpha=16)
out = ql(torch.randn(4, 256, device="musa"))    # 冻结 3-bit base + 可训练 LoRA
packed, absmax = q3bit.quantize_3bit(lin.weight.detach(), block=64)
w_dq = q3bit.dequantize_3bit(packed, absmax, lin.weight.shape, block=64)
logits = q3bit.gemm_3bit(x, packed, absmax, block=64)        # x @ dequant(w).T
grad_in = q3bit.gemm_3bit_transposed(dy, packed, absmax, block=64)
q3bit.convert_linears_3bit(model, block=64, lora_r=8)        # 原地替换；默认 skip lm_head

from bnb_musa.optim4bit import AdamW4bit, Lion4bit, SGD4bit, RMSprop4bit, Adagrad4bit, AdEMAMix4bit, Muon4bit
opt = AdamW4bit(model.parameters(), lr=1e-3, weight_decay=0.01)   # fp32 参数
opt.state_bytes()                                                # 实际状态字节
```

## 迁移时改了什么（为什么不能直接搬）

`q3bit.py` 与 `optim/*4bit.py` 默认用 ctypes 找 CPU native 符号（`libbitsandbytes_cpu.so` 的
`cbdequantize_3bit_cpu` / `cbq3bit_gemm_cpu` / `cbq3bit_gemm_t_cpu` / `coptimizer_update_4bit_blockwise_cpu`），
找不到才走纯 torch 回退；且回退路径里有多处 **CPU 假设**：

| 文件 | 原代码的 CPU 假设 | bnb_musa 的改法 |
|---|---|---|
| `q3bit.py` | `_native()` 尝试 `from .gdn_cpu import load_native` → 调 CPU 符号 | `_NATIVE_FORCED_OFF = True`（MUSA 无 gdn_cpu/native），永远纯 torch |
| `q3bit.py` `_quantize` | `torch.zeros(pad, dtype=flat.dtype)`（CPU）→ 与 musa `flat` 做 `torch.cat` 设备不匹配 | `device=flat.device` |
| `q3bit.py` `QuantLinear3bit.forward` | `F.linear(x2, w, self.bias)`：bias 可能 fp32 而 x 是 bf16 → dtype 不匹配 | bias 先 `.to(x.dtype)`；no_grad 的 gemm 路径同理 |
| `optim/adamw4bit.py` | `_QMAP` 是 CPU 表，`_QMAP[codes_musa]` 索引失败；`state1/state2/absmax1/absmax2`、pad 零张量都是 CPU | 新增 `_qmap_dev(device)` 缓存；所有 zeros/empty 加 `device=p.device`（`_unpack4`/`_pack4` 按输入 device 分配） |
| `optim/blockwise4bit.py` | `_deq` 用 CPU `_QMAP`；`_init_state`/`_requant` 的 zeros 在 CPU | 同上（`_deq` 用 `_qmap_dev(absmax.device)`，zeros 加 `device=p.device`） |
| `optim/muon4bit.py` | 状态 zeros 在 CPU | `device=p.device`（其余本就是纯 torch） |
| 3 个 optim 文件 | `_native()` 取 `..gdn_cpu.load_native` | `_FORCED_OFF = True`，走 `_fallback_step` / `_torch_step` |

`bnb_musa/__init__.py` import 时挂上 `q3bit`、`optim4bit` 子模块；新增 `bnb_musa/optim4bit/__init__.py`
统一导出；`__version__ = "0.2.0"`。API 名称与 fork 保持一致（含 `_set_force_torch` / `native_available` /
`state_bytes` / `BLOCKSIZE` / `zeropower_via_newtonschulz5` 等）。

## 实测（MTT S4000：torch 2.11.0.post1 + torch_musa 2.11.0.post1 / MUSA 5.2.0 + torchada 0.1.122 + bnb 0.50.2 + py3.10）

### q3bit（`native_available() == False`，纯 torch）

| 测试 | 结果 |
|---|---|
| `pack_3bit`/`unpack_3bit` 往返（37×64 uint8 codes） | equal=True；packed (37,24) uint8；device musa:0 |
| `quantize_3bit`/`dequantize_3bit` 512×512 f32，block=64 | rel_err **0.2157**（docstring 说 ≈22%）；dq float32 musa:0；packed (512,192) uint8 + absmax (512,8) f32 → **0.438 B/param**（fp32 的 10.9%） |
| 同上 block=128 | rel_err 0.2353 |
| `quantize_2bit`/`dequantize_2bit` 512×512 | rel_err 0.5058（实验性）；0.312 B/param |
| 非对齐 shape（37×53，pad 路径） | OK；rel_err 0.2121 |
| `gemm_3bit`（x 8×512） | vs `x @ dequant.T` maxdiff **0.00e+00**；vs 全精度 rel_err 0.2174；输出 float32 musa:0 |
| `gemm_3bit_transposed`（dy 8×512） | vs `y @ dequant` maxdiff **0.00e+00** |
| `QuantLinear3bit.from_linear`（256→128，lora_r=8） | packed (128,96)、absmax (128,4)、lora_A (8,256)、lora_B (128,8) 全在 musa:0 |
| forward vs 手写参考（base + LoRA） | rel_err **0.00e+00** |
| backward 梯度（x / lora_A / lora_B） | 与 fp32 autograd 参考 **cos = 1.000000，rel_err = 0.0000**（三者都是）；packed.grad = None（冻结） |
| no_grad（`gemm_3bit` 路径） | 与 grad 路径输出 rel diff 0.00e+00 |
| LoRA 用 `AdamW4bit` 训练 5 步 | loss 0.1094 → 0.1014 → 0.0615 → 0.0385 → **0.0275**；state_bytes 3168（3072 个 LoRA 参数 ≈ 1.03 B/param） |
| `convert_linears_3bit`（MLP 3 层，skip 最后一层） | 替换 2 层；forward/backward OK；trainable 6 张量 / 3,856 参数 |
| bf16 `QuantLinear3bit` | forward/backward OK；x.grad bf16 finite |

### optim4bit（全部状态张量在 musa:0）

| 优化器 | 对拍参考 | 相对误差（末步） | state_bytes（1024 参数） |
|---|---|---|---|
| `AdamW4bit` | `torch.optim.AdamW`，10 步，lr 1e-3，wd 0.01 | step1 0.0000 → step2 0.0002 → step5 0.0004 → step10 **0.0006** | **1056 B = 1.031 B/param**；fp32 AdamW 8192 B（8 B/param）→ **7.76× 省** |
| `Lion4bit` | fp32 Lion 参考，8 步 | 0.0001 | 0.516 B/param |
| `SGD4bit`（momentum=0.9, wd=0.01） | fp32 参考，8 步 | 0.0014 | 0.516 B/param |
| `RMSprop4bit`（alpha=0.99, wd=0.01） | fp32 参考，8 步 | 0.0264 | 0.516 B/param |
| `Adagrad4bit`（wd=0.01） | fp32 参考，8 步 | 0.0025 | 0.516 B/param |
| `AdEMAMix4bit` | fp32 参考，8 步 | 0.0006 | 1.547 B/param |
| `Muon4bit`（2D 32×48，6 步） | fp32 Muon 参考（含 Newton-Schulz） | 0.0011 | 0.516 B/param |
| `Muon4bit`（1D 512） | finite=True | — | 0.516 B/param |
| `AdamW4bit` n=300（非 256 倍数） | 3 步跑通 | finite=True | 528 B = 1.76 B/param（block padding 开销） |

内存换算：AdamW4bit 两状态 4bit → 1.031 B/param（fp32 AdamW 8 B/param，7.76× 省）；
单状态家族（Lion/SGD/RMSprop/Adagrad）与 Muon4bit 的 momentum → 0.516 B/param（fp32 单状态 4 B/param，7.75× 省）；
AdEMAMix4bit 1.547 B/param。RMSprop4bit 的 2.6% 偏差来自对 4-bit 量化后的平方梯度状态取 sqrt（小值量化误差），属预期。

原始输出：`results/bnb_musa_v020_q3bit_test.out`、`results/bnb_musa_v020_optim4bit_test.out`。

## 限制

- 纯 torch fallback：无 fused kernel，q3bit 的 GEMM 需要先反量化权重（`x.float() @ w.t()`），适合小模型/LoRA 验证，大模型推理慢。
- 4-bit 优化器只支持 fp32 参数；blocksize 固定 256（`BLOCKSIZE`）；非 256 倍数有 padding 开销（n=300 → 1.76 B/param）。
- `q3bit` 的 3-bit 稳定（rel_err ≈ 0.216）、2-bit 实验性（rel_err ≈ 0.506）；`BNB_Q3BIT_CLIP`（`torch.quantile`）分支未在 MUSA 上测。
- 3-bit 误差属算法设计（对称 blockwise 3-bit），不是迁移引入的。
- 其余 v0.1.0 限制不变：依赖 bnb 0.50.2 源码捕获、8bit optimizer 仅 adam/adamw/lamb/lion、需预装 torchada/torch_musa。
