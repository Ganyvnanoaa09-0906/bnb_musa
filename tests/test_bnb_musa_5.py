# -*- coding: utf-8 -*-
"""test_bnb_musa_5.py — PEFT LoRA 套在 bnb Linear4bit 上训练（QLoRA 机制）+ transformers 集成探查。"""
import sys, traceback
sys.path.insert(0, "/root/autodl-tmp")
import torch
import bnb_musa
import bitsandbytes as bnb
import torch.nn as nn

print("===== A) PEFT LoRA on bnb Linear4bit (toy MLP) =====")
torch.manual_seed(0)
try:
    from peft import LoraConfig, get_peft_model

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin1 = bnb.nn.Linear4bit(128, 256, bias=False, compute_dtype=torch.bfloat16,
                                          quant_type="nf4", compress_statistics=True)
            self.lin2 = bnb.nn.Linear4bit(256, 128, bias=False, compute_dtype=torch.bfloat16,
                                          quant_type="nf4", compress_statistics=True)
            self.act = nn.GELU()

        def forward(self, x):
            return self.lin2(self.act(self.lin1(x)))

    model = Toy().to("musa")
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["lin1", "lin2"], lora_dropout=0.0, bias="none")
    pm = get_peft_model(model, cfg)
    trainable = [(n, p.numel()) for n, p in pm.named_parameters() if p.requires_grad]
    print("  trainable params: %d tensors, %d total" % (len(trainable), sum(n for _, n in trainable)))
    print("  names:", [n for n, _ in trainable][:8])
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-3)
    losses = []
    for it in range(3):
        x = torch.randn(8, 128, device="musa", dtype=torch.bfloat16)
        out = pm(x)
        loss = out.float().pow(2).mean()
        opt.zero_grad()
        loss.backward()
        gn = sum((p.grad.float().norm() ** 2).item() for p in pm.parameters() if p.requires_grad and p.grad is not None) ** 0.5
        opt.step()
        losses.append(round(loss.item(), 4))
        print("  step %d loss=%.4f grad_norm(trainable)=%.4f" % (it + 1, loss.item(), gn))
    print("  losses:", losses, "｜ finite all:", all(torch.isfinite(p).all() for p in pm.parameters() if p.requires_grad))
except Exception as e:  # noqa: BLE001
    print("  PEFT FAIL %s: %s" % (type(e).__name__, str(e)[:400]))
    traceback.print_exc(limit=5)

print("\n===== B) transformers BitsAndBytesConfig 集成探查 =====")
try:
    import transformers
    from transformers import BitsAndBytesConfig, LlamaConfig, AutoModelForCausalLM
    print("  transformers", transformers.__version__)
    cfg = LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4)
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    m.save_pretrained("/root/autodl-tmp/_tiny_llama")
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    try:
        qm = AutoModelForCausalLM.from_pretrained("/root/autodl-tmp/_tiny_llama", quantization_config=bnb_cfg,
                                                   dtype=torch.bfloat16, device_map={"": "musa"})
        print("  from_pretrained 4bit OK:", type(qm).__name__, next(qm.parameters()).device)
        ids = torch.randint(0, 256, (2, 8), device="musa")
        o = qm(input_ids=ids)
        print("  forward loss:", float(o.loss) if o.loss is not None else None)
    except Exception as e:  # noqa: BLE001
        print("  HF 4bit from_pretrained FAIL %s: %s" % (type(e).__name__, str(e)[:500]))
        traceback.print_exc(limit=4)
except Exception as e:  # noqa: BLE001
    print("  transformers FAIL %s: %s" % (type(e).__name__, str(e)[:300]))
    traceback.print_exc(limit=3)
print("DONE")
