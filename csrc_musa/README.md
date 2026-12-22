# csrc_musa — native MUSA kernels for bnb_musa v0.3.0

Single source file `bnb_musa_kernels.mu` (plain MUSA C++, compiled with Moore Threads `mcc`):

- `bnb_musa_quantize_4bit` / `bnb_musa_dequantize_4bit` (NF4/FP4 blockwise)
- `bnb_musa_gemm_4bit` — fused `C = A @ dequant_4bit(B)^T`
- `bnb_musa_dequantize_3bit` / `bnb_musa_gemm_3bit` / `bnb_musa_gemm_3bit_transposed`
- `bnb_musa_optimizer_update_4bit_blockwise` — AdamW4bit / Lion4bit / SGD4bit / RMSprop4bit / Adagrad4bit / AdEMAMix4bit
- `bnb_musa_abi_version`

Build (MTT S4000 / MUSA 5.2.0):

```bash
bash build.sh     # writes ../bnb_musa/libbitsandbytes_musa.so
# MCC=/path/to/mcc MUSA_HOME=/usr/local/musa OUT=/tmp/lib.so bash build.sh
```

The compiled library is optional: bnb_musa falls back to pure PyTorch when it is missing or
`BNB_MUSA_NATIVE=0`. See `docs/dev20_bnb_musa_v0.3.0_EN.md` for measured results and limitations.