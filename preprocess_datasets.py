# %% [markdown]
# # Dataset Preprocessing for Qwen 3.5 27B Unsloth Fine-tuning
# This script preprocesses 8 HuggingFace datasets into ChatML format.

# %% Cell 1: Install & Imports
# Run this cell first to install dependencies
# !pip install datasets pandas tqdm

import os
import json
import random
from datasets import load_dataset
from tqdm import tqdm

# Create data directory
os.makedirs("data", exist_ok=True)

print("Setup complete. Data directory created.")

# %% Cell 2: Helper Functions

def to_chatml(system: str, user: str, assistant: str) -> str:
    """Convert to ChatML format for Qwen 3.5"""
    text = f"<|im_start|>system\n{system}<|im_end|>\n"
    text += f"<|im_start|>user\n{user}<|im_end|>\n"
    text += f"<|im_start|>assistant\n{assistant}<|im_end|>"
    return text

def save_jsonl(data: list, filename: str):
    """Save list of dicts to JSONL file"""
    filepath = os.path.join("data", filename)
    with open(filepath, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(data)} samples to {filepath}")
    return len(data)

def load_jsonl(filename: str) -> list:
    """Load JSONL file to list of dicts"""
    filepath = os.path.join("data", filename)
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

# Track statistics for report
dataset_stats = {}

print("Helper functions defined.")

# %% Cell 3: Cybersecurity-Dataset-Heimdall-v1.1

print("Loading AlicanKiraz0/Cybersecurity-Dataset-Heimdall-v1.1...")
ds = load_dataset("AlicanKiraz0/Cybersecurity-Dataset-Heimdall-v1.1", split="train")

processed = []
for row in tqdm(ds, desc="Processing Heimdall"):
    text = to_chatml(
        system=row["system"],
        user=row["user"],
        assistant=row["assistant"]
    )
    processed.append({"text": text})

count = save_jsonl(processed, "processed_cybersecurity_heimdall.jsonl")
dataset_stats["Cybersecurity-Heimdall-v1.1"] = count

# Print sample
print("\nSample:")
print(processed[0]["text"][:500] + "...")

# %% Cell 4: Cybersecurity-Dataset-v1

print("Loading AlicanKiraz0/Cybersecurity-Dataset-v1...")
ds = load_dataset("AlicanKiraz0/Cybersecurity-Dataset-v1", split="train")

processed = []
for row in tqdm(ds, desc="Processing Cybersecurity-v1"):
    text = to_chatml(
        system=row["system"],
        user=row["user"],
        assistant=row["assistant"]
    )
    processed.append({"text": text})

count = save_jsonl(processed, "processed_cybersecurity_v1.jsonl")
dataset_stats["Cybersecurity-v1"] = count

print(f"\nSample:\n{processed[0]['text'][:500]}...")

# %% Cell 5: Turkish-SFT-Dataset-v1.0

print("Loading AlicanKiraz0/Turkish-SFT-Dataset-v1.0...")
ds = load_dataset("AlicanKiraz0/Turkish-SFT-Dataset-v1.0", split="train")

processed = []
for row in tqdm(ds, desc="Processing Turkish-SFT"):
    text = to_chatml(
        system=row["system"],
        user=row["user"],
        assistant=row["assistant"]
    )
    processed.append({"text": text})

count = save_jsonl(processed, "processed_turkish_sft.jsonl")
dataset_stats["Turkish-SFT-v1.0"] = count

print(f"\nSample:\n{processed[0]['text'][:500]}...")

# %% Cell 6: Agentic-Chain-of-Thought-Coding-SFT-Dataset-v1.1

print("Loading AlicanKiraz0/Agentic-Chain-of-Thought-Coding-SFT-Dataset-v1.1...")
ds = load_dataset("AlicanKiraz0/Agentic-Chain-of-Thought-Coding-SFT-Dataset-v1.1", split="train")

processed = []
for row in tqdm(ds, desc="Processing Agentic-CoT-Coding"):
    text = to_chatml(
        system=row["system"],
        user=row["user"],
        assistant=row["assistant"]
    )
    processed.append({"text": text})

count = save_jsonl(processed, "processed_agentic_coding.jsonl")
dataset_stats["Agentic-CoT-Coding-v1.1"] = count

print(f"\nSample:\n{processed[0]['text'][:500]}...")

# %% Cell 7: Turkish-Finance-SFT-Dataset

print("Loading AlicanKiraz0/Turkish-Finance-SFT-Dataset...")
ds = load_dataset("AlicanKiraz0/Turkish-Finance-SFT-Dataset", split="train")

processed = []
for row in tqdm(ds, desc="Processing Turkish-Finance"):
    text = to_chatml(
        system=row["system"],
        user=row["user"],
        assistant=row["assistant"]
    )
    processed.append({"text": text})

count = save_jsonl(processed, "processed_turkish_finance.jsonl")
dataset_stats["Turkish-Finance-SFT"] = count

print(f"\nSample:\n{processed[0]['text'][:500]}...")

# %% Cell 8: nvidia/OpenCodeInstruct (filtered by average_test_score == "1")

print("Loading nvidia/OpenCodeInstruct...")
print("This is a large dataset (5M rows). Loading may take several minutes...")
ds = load_dataset("nvidia/OpenCodeInstruct", split="train")

CODING_SYSTEM_PROMPT = """You are an expert programmer. Provide clear, correct, and efficient code solutions. Think through the problem carefully before writing code."""

print(f"Total rows: {len(ds)}")
print("Filtering rows where average_test_score == '1'...")

processed = []
for row in tqdm(ds, desc="Processing OpenCodeInstruct"):
    # Filter: only keep rows with perfect test score
    if str(row["average_test_score"]) == "1":
        text = to_chatml(
            system=CODING_SYSTEM_PROMPT,
            user=row["input"],
            assistant=row["output"]
        )
        processed.append({"text": text})

count = save_jsonl(processed, "processed_opencodeinstruct.jsonl")
dataset_stats["OpenCodeInstruct (filtered)"] = count

print(f"\nFiltered from {len(ds)} to {count} rows (average_test_score == 1)")
print(f"\nSample:\n{processed[0]['text'][:500]}...")

# %% Cell 9: jasonrqh/Math-CoT-20k

print("Loading jasonrqh/Math-CoT-20k...")
ds = load_dataset("jasonrqh/Math-CoT-20k", split="train")

MATH_SYSTEM_PROMPT = """You are an expert mathematician. Solve problems step-by-step with clear reasoning. Show your complete thought process before giving the final answer."""

processed = []
for row in tqdm(ds, desc="Processing Math-CoT-20k"):
    text = to_chatml(
        system=MATH_SYSTEM_PROMPT,
        user=row["question"],
        assistant=row["response"]
    )
    processed.append({"text": text})

count = save_jsonl(processed, "processed_math_cot.jsonl")
dataset_stats["Math-CoT-20k"] = count

print(f"\nSample:\n{processed[0]['text'][:500]}...")

# %% Cell 10: nvidia/Llama-Nemotron-Post-Training-Dataset (SFT: code, math, science)

print("Loading nvidia/Llama-Nemotron-Post-Training-Dataset (SFT splits: code, math, science)...")

DEFAULT_SYSTEM_PROMPT = """You are a helpful AI assistant. Provide detailed, accurate, and thoughtful responses."""

def process_nemotron_row(row):
    """Process a single Nemotron SFT row to ChatML format"""
    # Get system prompt if available
    system = row.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
    if not system or system.strip() == "":
        system = DEFAULT_SYSTEM_PROMPT

    # Extract conversation from input array
    input_messages = row.get("input", [])

    # Build conversation - input contains the conversation history
    user_parts = []
    assistant_parts = []

    for msg in input_messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            user_parts.append(content)
        elif role == "assistant":
            assistant_parts.append(content)

    # Combine user messages (typically just one)
    user = "\n".join(user_parts) if user_parts else ""

    # The output field contains the final assistant response
    output = row.get("output", "")

    # Combine any assistant parts from input with the output
    if assistant_parts:
        assistant = "\n".join(assistant_parts) + "\n" + output
    else:
        assistant = output

    if not user or not assistant:
        return None

    return to_chatml(system=system, user=user, assistant=assistant)

# Load each split separately
processed = []
splits_to_load = ["code", "math", "science"]

for split_name in splits_to_load:
    print(f"\nLoading split: {split_name}...")
    try:
        ds = load_dataset("nvidia/Llama-Nemotron-Post-Training-Dataset", "SFT", split=split_name)
        print(f"  {split_name}: {len(ds)} rows")

        for row in tqdm(ds, desc=f"Processing Nemotron-{split_name}"):
            text = process_nemotron_row(row)
            if text:
                processed.append({"text": text})
    except Exception as e:
        print(f"  Error loading {split_name}: {e}")

count = save_jsonl(processed, "processed_nemotron_sft.jsonl")
dataset_stats["Nemotron-SFT (code/math/science)"] = count

if processed:
    print(f"\nSample:\n{processed[0]['text'][:500]}...")

# %% Cell 11: Merge All Datasets

print("Merging all processed datasets...")

all_data = []
processed_files = [
    "processed_cybersecurity_heimdall.jsonl",
    "processed_cybersecurity_v1.jsonl",
    "processed_turkish_sft.jsonl",
    "processed_agentic_coding.jsonl",
    "processed_turkish_finance.jsonl",
    "processed_opencodeinstruct.jsonl",
    "processed_math_cot.jsonl",
    "processed_nemotron_sft.jsonl"
]

for filename in processed_files:
    filepath = os.path.join("data", filename)
    if os.path.exists(filepath):
        data = load_jsonl(filename)
        print(f"  Loaded {len(data)} from {filename}")
        all_data.extend(data)
    else:
        print(f"  Warning: {filename} not found, skipping...")

print(f"\nTotal samples before shuffle: {len(all_data)}")

# Shuffle the data
random.seed(42)
random.shuffle(all_data)

# Save merged dataset
save_jsonl(all_data, "final_merged_dataset.jsonl")
dataset_stats["TOTAL (merged)"] = len(all_data)

print(f"\nFinal merged dataset: {len(all_data)} samples")

# %% Cell 12: Generate Report

print("Generating DATASET_REPORT.md...")

report_content = """# Dataset Preprocessing Report

## Overview
This report summarizes the preprocessing of 8 HuggingFace datasets for Qwen 3.5 27B Unsloth fine-tuning.

## Dataset Suitability

| Dataset | Suitable | Reason |
|---------|----------|--------|
| Cybersecurity-Heimdall-v1.1 | ✅ Yes | High-quality defensive cybersecurity Q&A |
| Cybersecurity-v1 | ✅ Yes | Foundational cybersecurity knowledge |
| Turkish-SFT-v1.0 | ✅ Yes | Turkish language instruction following |
| Agentic-CoT-Coding-v1.1 | ✅ Yes | Chain-of-thought coding with tool patterns |
| Turkish-Finance-SFT | ✅ Yes | Turkish financial domain knowledge |
| OpenCodeInstruct | ✅ Yes | Verified code solutions (test_score=1 filter) |
| Math-CoT-20k | ✅ Yes | Long-form mathematical reasoning |
| Nemotron-SFT (code/math/science) | ✅ Yes | NVIDIA's high-quality SFT data |

## Row Counts

| Dataset | Rows |
|---------|------|
"""

for name, count in dataset_stats.items():
    report_content += f"| {name} | {count:,} |\n"

report_content += """
## Expected Capability Improvements

### Strong Improvement Expected
- **Coding**: OpenCodeInstruct provides millions of verified code solutions. Combined with Nemotron-code and Agentic-CoT-Coding, this creates a strong coding foundation.
- **Math Reasoning**: Math-CoT-20k offers long chain-of-thought mathematical reasoning. Nemotron-math adds additional mathematical problem-solving data.

### Moderate Improvement Expected
- **Science**: Nemotron-science split provides scientific reasoning capabilities.
- **Cybersecurity**: Two specialized datasets (Heimdall + v1) cover defensive security topics.
- **Turkish Language**: Two Turkish datasets improve multilingual capability for Turkish.
- **Agentic/Tool Use**: Agentic-CoT-Coding includes structured tool-calling patterns.

### Niche Improvement
- **Turkish Finance**: Specialized financial domain knowledge in Turkish.

## Notes

1. All datasets were converted to ChatML format for Qwen 3.5 compatibility.
2. OpenCodeInstruct was filtered to only include rows where `average_test_score == "1"` (verified correct solutions).
3. Nemotron dataset used only SFT splits: code, math, science (as requested).
4. Final dataset is shuffled with seed=42 for reproducibility.

## Verification

To load the final dataset with HuggingFace:
```python
from datasets import load_dataset
ds = load_dataset("json", data_files="data/final_merged_dataset.jsonl")
print(ds)
```

To use with Unsloth:
```python
from unsloth import FastLanguageModel
from datasets import load_dataset

dataset = load_dataset("json", data_files="data/final_merged_dataset.jsonl", split="train")
# Dataset is ready - each row has a "text" column with ChatML formatted content
```
"""

report_path = os.path.join("data", "DATASET_REPORT.md")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_content)

print(f"Report saved to {report_path}")
print("\n" + "="*50)
print("PREPROCESSING COMPLETE")
print("="*50)
print(f"\nTotal training samples: {dataset_stats.get('TOTAL (merged)', 0):,}")
print(f"\nOutput files in ./data/:")
for f in processed_files + ["final_merged_dataset.jsonl", "DATASET_REPORT.md"]:
    print(f"  - {f}")
