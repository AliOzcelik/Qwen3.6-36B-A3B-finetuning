# Hyperparameter Choices for Qwen3.6-35B-A3B LoRA Fine-tuning

## LoRA Parameters

| Parameter | Value | Why | Alternatives |
|-----------|-------|-----|--------------|
| `r` (rank) | 64 | Higher rank captures more complex patterns. Multi-domain dataset (code, math, cybersecurity, Turkish) benefits from increased capacity. | 16-32 for single-domain, 128 for very complex tasks |
| `lora_alpha` | 128 | Set to 2×r. Effective learning rate scales as alpha/r, so alpha=128 with r=64 gives stable scaling factor of 2. | Equal to r (alpha=64) for more conservative updates |
| `lora_dropout` | 0.05 | Light regularization. Large dataset reduces overfitting risk. | 0.1 for smaller datasets, 0 if dataset is very large |
| `target_modules` | q,k,v,o,gate,up,down | Full adaptation of attention + MLP layers. MoE models benefit from adapting feed-forward layers. | Attention-only (q,k,v,o) for faster training |

## Training Parameters

| Parameter | Value | Why | Alternatives |
|-----------|-------|-----|--------------|
| `learning_rate` | 2e-5 | Conservative for 35B model stability. LoRA allows slightly higher LR than full fine-tuning. | 1e-5 for more stability, 5e-5 for faster convergence |
| `batch_size` | 4 | 128GB VRAM allows larger batches. Reduces gradient noise. | 1-2 if VRAM limited, 8 if memory permits |
| `gradient_accumulation` | 4 | Effective batch = 16. Larger effective batch improves gradient estimates. | 8 for effective batch=32 if training is unstable |
| `warmup_ratio` | 0.03 | 3% warmup prevents early training instability. | 0.05-0.1 for smaller datasets |
| `num_epochs` | 1 | Large dataset (millions of samples). Multiple epochs risk overfitting. | 2-3 for datasets under 100k samples |
| `weight_decay` | 0.01 | Standard L2 regularization. | 0.001 for less regularization, 0.1 for stronger |
| `lr_scheduler` | cosine | Smooth decay to near-zero. Works well for single-epoch training. | linear decay, constant with warmup |
| `max_seq_length` | 4096 | Balances context length vs memory. Sufficient for most instruction-following tasks. | 2048 for memory savings, 8192 for longer contexts |

## Precision

| Parameter | Value | Why | Alternatives |
|-----------|-------|-----|--------------|
| `bf16` | True | Blackwell GPU has native BF16 support. Better numerical stability than FP16. | FP16 on older GPUs (Ampere/Volta) |
| `quantization` | None (16-bit) | Full precision preserves model quality. 128GB VRAM is sufficient. | 4-bit QLoRA if VRAM limited |

## Hardware-Specific (ASUS Ascent GX10)

- **Flash Attention 2**: Enabled for memory-efficient attention on Blackwell architecture
- **Gradient Checkpointing**: Enabled to trade compute for memory
- **Device Map**: "auto" for optimal layer distribution

## Quick Reference: When to Adjust

| Scenario | Adjustment |
|----------|------------|
| Out of Memory | Reduce batch_size to 2, max_seq_length to 2048 |
| Training too slow | Increase batch_size, reduce gradient_accumulation |
| Loss not decreasing | Increase learning_rate to 5e-5, check data quality |
| Overfitting (val loss increases) | Increase lora_dropout to 0.1, add more regularization |
| Underfitting | Increase lora_r to 128, train for more epochs |
