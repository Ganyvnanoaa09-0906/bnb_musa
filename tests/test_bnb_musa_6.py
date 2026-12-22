# -*- coding: utf-8 -*-
"""test_bnb_musa_6.py — HF tiny Llama 4bit/8bit 加载 + loss/backward + PEFT LoRA 训练。"""
import sys, traceback
sys.path.insert(0, "/root/autodl-tmp")
import torch
import bnb_musa
import bitsandbytes as bnb
from transformers import BitsAndBytesConfig, LlamaConfig, AutoModelForCausalLM

path = "/root/autodl-tmp/_tiny_llama"
torch.manual_seed(0)
print("===== A) HF tiny Llama load_in_4bit: forward loss + backward =====")
try:
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    qm = AutoModelForCausalLM.from_pretrained(path, quantization_config=bnb_cfg, dtype=torch.bfloat16,
                                               device_map={"": "musa"})
    ids = torch.randint(0, 256, (2, 8), device="musa")
    o = qm(input_ids=ids, labels=ids)
    print("  loss:", float(o.loss), "logits", tuple(o.logits.shape), o.logits.dtype)
    o.loss.backward()
    grads = [(n, p.grad is not None) for n, p in qm.named_parameters() if p.requires_grad]
    print("  requires_grad params:", len(grads), "with grad:", sum(1 for _, g in grads if g))
    print("  lm_head.grad finite:", bool(torch.isfinite(qm.lm_head.weight.grad).all()) if qm.lm_head.weight.grad is not None else None)
    qmods = [m for m in qm.modules() if type(m).__name__ == "Linear4bit"]
    print("  Linear4bit layers:", len(qmods), "｜ first weight", qmods[0].weight.dtype, qmods[0].weight.shape, qmods[0].weight.device)
except Exception as e:  # noqa: BLE001
    print("  A FAIL %s: %s" % (type(e).__name__, str(e)[:500]))
    traceback.print_exc(limit=6)

print("\n===== B) HF tiny Llama + PEFT LoRA 训练 2 步 =====")
try:
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    qm = AutoModelForCausalLM.from_pretrained(path, quantization_config=bnb_cfg, dtype=torch.bfloat16,
                                               device_map={"": "musa"})
    qm.gradient_checkpointing_enable()
    qm.enable_input_require_grads()
    lcfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05,
                      bias="none", task_type="CAUSAL_LM")
    pm = get_peft_model(qm, lcfg)
    pm.config.use_cache = False
    tr = [(n, p.numel()) for n, p in pm.named_parameters() if p.requires_grad]
    print("  trainable: %d tensors / %d params" % (len(tr), sum(n for _, n in tr)))
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-3)
    for it in range(2):
        ids = torch.randint(0, 256, (2, 12), device="musa")
        out = pm(input_ids=ids, labels=ids)
        opt.zero_grad()
        out.loss.backward()
        gn = sum((p.grad.float().norm() ** 2).item() for p in pm.parameters() if p.requires_grad and p.grad is not None) ** 0.5
        opt.step()
        print("  step %d loss=%.4f grad_norm=%.4f" % (it + 1, float(out.loss), gn))
except Exception as e:  # noqa: BLE001
    print("  B FAIL %s: %s" % (type(e).__name__, str(e)[:500]))
    traceback.print_exc(limit=8)

print("\n===== C) HF load_in_8bit 探查 =====")
try:
    cfg8 = BitsAndBytesConfig(load_in_8bit=True)
    m8 = AutoModelForCausalLM.from_pretrained(path, quantization_config=cfg8, dtype=torch.float16,
                                               device_map={"": "musa"})
    ids = torch.randint(0, 256, (2, 8), device="musa")
    o8 = m8(input_ids=ids, labels=ids)
    print("  8bit HF loss:", float(o8.loss), "｜ modules:", type(next(m for m in m8.modules() if type(m).__name__=="Linear8bitLt")).__name__)
except Exception as e:  # noqa: BLE001
    print("  C FAIL %s: %s" % (type(e).__name__, str(e)[:300]))
    traceback.print_exc(limit=4)
print("DONE")
