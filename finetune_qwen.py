# %% [markdown]
# # Fine-tuning Qwen3.6-35B-A3B with LoRA
# 16-bit (bfloat16) LoRA fine-tuning using transformers + PEFT
# Target: ASUS Ascent GX10 (128GB VRAM, Blackwell GPU, Linux)

# %% Cell 1: Imports & Setup
import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from trl import SFTTrainer, SFTConfig

# Configuration
MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
DATASET_PATH = "data/final_merged_dataset.jsonl"
OUTPUT_DIR = "outputs/qwen3.6-35b-lora"
MAX_SEQ_LENGTH = 4096

# Set environment for better performance on Linux
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Check GPU
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")

# %% Cell 2: Load Model & Tokenizer

print(f"\nLoading model: {MODEL_ID}")
print("This may take several minutes for a 35B model...")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    padding_side="right",
)

# Ensure pad token is set
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

# Load model in bfloat16 (no quantization)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="flash_attention_2",  # Use Flash Attention 2 if available
)

# Enable gradient checkpointing for memory efficiency
model.gradient_checkpointing_enable()

print(f"\nModel loaded successfully")
print(f"Model dtype: {model.dtype}")
print(f"Model device: {model.device}")

# %% Cell 3: Configure LoRA

# LoRA Configuration
# - r=64: Higher rank for diverse multi-domain dataset (code, math, cybersecurity, Turkish)
# - alpha=128: 2x rank for stable effective learning rate
# - dropout=0.05: Light regularization for large dataset
# - target_modules: Attention (q,k,v,o) + MLP (gate, up, down) for comprehensive adaptation

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    bias="none",
    inference_mode=False,
)

# Apply LoRA to model
model = get_peft_model(model, lora_config)

# Print trainable parameters
model.print_trainable_parameters()

# %% Cell 4: Load & Prepare Dataset

print(f"\nLoading dataset from: {DATASET_PATH}")
dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
print(f"Dataset size: {len(dataset)} samples")

# Preview a sample
print("\nSample preview:")
print(dataset[0]["text"][:500] + "...")

# %% Cell 5: Training Configuration

# Training arguments optimized for ASUS Ascent GX10 (128GB VRAM)
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,

    # Batch size settings
    # - per_device_batch_size=4: Comfortable with 128GB VRAM
    # - gradient_accumulation=4: Effective batch size = 16
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,

    # Learning rate settings
    # - lr=2e-5: Conservative for large model stability
    # - warmup_ratio=0.03: 3% warmup for smooth start
    # - cosine scheduler: Gradual decay
    learning_rate=2e-5,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",

    # Training duration
    # - 1 epoch: Sufficient for large diverse dataset
    num_train_epochs=1,

    # Regularization
    weight_decay=0.01,

    # Precision
    bf16=True,
    fp16=False,

    # Logging
    logging_steps=10,
    logging_first_step=True,

    # Saving
    save_strategy="steps",
    save_steps=500,
    save_total_limit=3,

    # Optimization
    optim="adamw_torch",
    gradient_checkpointing=True,
    max_grad_norm=1.0,

    # Sequence length
    max_seq_length=MAX_SEQ_LENGTH,

    # Dataset
    dataset_text_field="text",
    packing=False,  # Disable packing for ChatML format

    # Misc
    report_to="none",  # Set to "wandb" if using Weights & Biases
    seed=42,

    # Disable neftune noise (optional, can enable for regularization)
    neftune_noise_alpha=None,
)

# %% Cell 6: Initialize Trainer & Train

print("\nInitializing trainer...")

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
)

print("\nStarting training...")
print(f"  Total samples: {len(dataset)}")
print(f"  Batch size: {training_args.per_device_train_batch_size}")
print(f"  Gradient accumulation: {training_args.gradient_accumulation_steps}")
print(f"  Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"  Learning rate: {training_args.learning_rate}")
print(f"  Max sequence length: {MAX_SEQ_LENGTH}")
print(f"  Epochs: {training_args.num_train_epochs}")

# Train
trainer.train()

print("\nTraining complete!")

# %% Cell 7: Save Model

print(f"\nSaving LoRA adapter to: {OUTPUT_DIR}")

# Save the LoRA adapter
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("LoRA adapter saved successfully!")

# Print saved files
print("\nSaved files:")
for f in os.listdir(OUTPUT_DIR):
    filepath = os.path.join(OUTPUT_DIR, f)
    size = os.path.getsize(filepath) / 1e6
    print(f"  {f}: {size:.1f} MB")

# %% Cell 8: (Optional) Merge LoRA with Base Model

# Uncomment the following code to merge LoRA weights with the base model
# This creates a standalone fine-tuned model (larger file size)

"""
from peft import PeftModel

print("Merging LoRA adapter with base model...")

# Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

# Load and merge LoRA
model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
merged_model = model.merge_and_unload()

# Save merged model
MERGED_OUTPUT_DIR = "outputs/qwen3.6-35b-merged"
merged_model.save_pretrained(MERGED_OUTPUT_DIR)
tokenizer.save_pretrained(MERGED_OUTPUT_DIR)

print(f"Merged model saved to: {MERGED_OUTPUT_DIR}")
"""

# %% Cell 9: Quick Inference Test

print("\n" + "="*50)
print("FINE-TUNING COMPLETE")
print("="*50)

print(f"""
Summary:
- Model: {MODEL_ID}
- LoRA rank: {lora_config.r}
- LoRA alpha: {lora_config.lora_alpha}
- Output: {OUTPUT_DIR}

To load and use the fine-tuned model:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    "{MODEL_ID}",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

# Load LoRA adapter
model = PeftModel.from_pretrained(base_model, "{OUTPUT_DIR}")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("{OUTPUT_DIR}")

# Generate
inputs = tokenizer("Your prompt here", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```
""")
