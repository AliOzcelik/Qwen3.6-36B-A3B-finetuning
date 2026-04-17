# Qwen3.6-35B-A3B LoRA Fine-tuning

Fine-tuning Qwen3.6-35B-A3B (MoE: 35B total, 3B active) using 16-bit LoRA on multi-domain instruction data.

## Hardware

- **Device**: ASUS Ascent GX10
- **GPU**: NVIDIA Blackwell, 128GB unified memory
- **OS**: Linux

## Dataset

8 datasets preprocessed into ChatML format (~millions of samples):

| Dataset | Domain | Samples |
|---------|--------|---------|
| nvidia/OpenCodeInstruct | Code (verified, test_score=1) | Large |
| nvidia/Llama-Nemotron-Post-Training-Dataset | Code, Math, Science (SFT) | Large |
| jasonrqh/Math-CoT-20k | Math reasoning (CoT) | 20k |
| AlicanKiraz0/Cybersecurity-Dataset-Heimdall-v1.1 | Cybersecurity | 21k |
| AlicanKiraz0/Cybersecurity-Dataset-v1 | Cybersecurity | 2.4k |
| AlicanKiraz0/Turkish-SFT-Dataset-v1.0 | Turkish general | 5.5k |
| AlicanKiraz0/Turkish-Finance-SFT-Dataset | Turkish finance | 2.4k |
| AlicanKiraz0/Agentic-Chain-of-Thought-Coding-SFT-Dataset-v1.1 | Agentic coding | 3.7k |

## Hyperparameters

### LoRA Config
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| rank (r) | 64 | Higher rank for multi-domain diversity |
| alpha | 128 | 2×r for stable scaling |
| dropout | 0.05 | Light regularization |
| modules | q,k,v,o,gate,up,down | Full attention + MLP adaptation |

### Training Config
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| learning_rate | 2e-5 | Conservative for large model |
| batch_size | 4 | 128GB VRAM allows larger batches |
| grad_accumulation | 4 | Effective batch = 16 |
| epochs | 1 | Large dataset, single pass sufficient |
| max_seq_length | 4096 | Balance context vs memory |
| precision | bfloat16 | Native Blackwell support, no quantization |

See [HYPERPARAMETERS.md](HYPERPARAMETERS.md) for detailed explanations and alternatives.

## Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Preprocess datasets
```bash
python preprocess_datasets.py
```
Outputs: `data/final_merged_dataset.jsonl`

### 3. Fine-tune
```bash
python finetune_qwen.py
```
Outputs: `outputs/qwen3.6-35b-lora/`

### 4. Load fine-tuned model
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.6-35B-A3B",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, "outputs/qwen3.6-35b-lora")
tokenizer = AutoTokenizer.from_pretrained("outputs/qwen3.6-35b-lora")
```

## File Structure

```
├── README.md
├── requirements.txt
├── HYPERPARAMETERS.md
├── preprocess_datasets.py
├── finetune_qwen.py
├── data/
│   ├── final_merged_dataset.jsonl
│   └── DATASET_REPORT.md
└── outputs/
    └── qwen3.6-35b-lora/
```

## Expected Improvements

- **Strong**: Coding (verified solutions), Math reasoning (long CoT)
- **Moderate**: Science, Cybersecurity, Turkish language, Agentic capabilities
- **Niche**: Turkish finance domain
