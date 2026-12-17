#!/usr/bin/env python
"""
Script to fine‑tune a transformer model with LoRA on a small Vietnamese instruction dataset.

It expects:
- A HuggingFace model name or path (e.g., "google/gemma-2b-it").
- A JSONLines file with Vietnamese instruction/answer pairs (see data/processed/vi_instructions.jsonl).
- LoRA parameters (rank, alpha, dropout) supplied via CLI.
- Output directory for the trained checkpoint.

The training loop is deliberately minimal so that the experiment can be reproduced
with a single GPU in under 30 minutes for a 2 B‑parameter model.

Usage
-----
```bash
python scripts/train_model.py \
    --model_name "google/gemma-2b-it" \
    --train_data "data/processed/vi_instructions.jsonl" \
    --output_dir "runs/vietnamese-gemma-2b-lora" \
    --lora_rank 64 \
    --lora_alpha 16 \
    --lora_dropout 0.1 \
    --epochs 1 \
    --batch_size 8 \
    --seed 42
```
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_instructions(path: str) -> Dataset:
    """Load a JSONL file where each line is {"instruction": ..., "output": ...}."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            # Ensure required keys
            instr = obj.get("instruction", "")
            out = obj.get("output", "")
            records.append({"instruction": instr, "output": out})
    ds = Dataset.from_list(records)
    return ds


def _find_target_modules(model) -> list:
    """Find names of layers suitable for LoRA insertion.

    Heuristic:
    - For models with nn.Linear layers containing "proj" (e.g. QProj, VProj) pick those.
    - For GPT2-style models, the attention layers are Conv1D named c_attn/c_proj,
      so we capture those by name pattern.
    - Fallback to a common list that works for many architectures.
    """
    target = []
    for name, module in model.named_modules():
        # nn.Linear check (covers most models)
        if isinstance(module, torch.nn.Linear) and "proj" in name.lower():
            target.append(name.split(".")[-1])
        # Conv1D (GPT2) case – PEFT can handle Conv1D with LoRA if target name includes c_attn/c_proj
        if hasattr(module, "out_proj") or ("c_attn" in name.lower()) or ("c_proj" in name.lower()):
            # For Conv1D we just keep the base name
            target.append(name.split(".")[-1])
    # Deduplicate while preserving order
    seen = set()
    uniq = []
    for t in target:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    # If we found nothing, return a generic fallback that works for many models
    if not uniq:
        return ["q_proj", "v_proj"]  # common for Gemini, Llama, etc.
    return uniq


def main():
    parser = argparse.ArgumentParser(description="LoRA fine‑tuning on Vietnamese instructions")
    parser.add_argument("--model_name", type=str, required=True, help="HuggingFace model id or local path")
    parser.add_argument("--train_data", type=str, required=True, help="Path to JSONL instructions")
    parser.add_argument("--output_dir", type=str, required=True, help="Where to save the checkpoint")
    parser.add_argument("--lora_rank", type=int, default=64, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=float, default=16.0, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Per‑device train batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    set_seed(args.seed)

    # -------------------------------------------------
    # 1. Load tokenizer & model
    # -------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    # Load model in default precision (no 4‑bit quantisation to keep it simple)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    # Determine suitable target modules for LoRA
    target_modules = _find_target_modules(model)
    print(f"Detected target modules for LoRA: {target_modules}")

    # Inject LoRA
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # -------------------------------------------------
    # 2. Load & prepare training data
    # -------------------------------------------------
    train_ds = load_instructions(args.train_data)

    # Simple templating: "Instruction: <inst>\nAnswer: <out>"
    def preprocess(example):
        prompt = f"Instruction: {example['instruction']}\nAnswer: "
        tokenized_inputs = tokenizer(prompt, truncation=True, max_length=512)
        labels = tokenized_inputs["input_ids"].copy()
        # Mask the prompt part so only the answer contributes to loss (causal LM already does this,
        # but we set -100 for the prompt tokens to keep things clear)
        prompt_len = len(tokenized_inputs["input_ids"])
        labels = [lbl if idx >= prompt_len else -100 for idx, lbl in enumerate(labels)]
        tokenized_inputs["labels"] = labels
        return tokenized_inputs

    train_ds = train_ds.map(preprocess, remove_columns=train_ds.column_names)

    # -------------------------------------------------
    # 3. Training arguments
    # -------------------------------------------------
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,
        bf16=False,
        logging_steps=10,
        save_steps=500,
        report_to="none",
        seed=args.seed,
    )

    # -------------------------------------------------
    # 4. Trainer
    # -------------------------------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)
    print(f"✅ Training finished. Checkpoint saved to {args.output_dir}")


if __name__ == "__main__":
    main()
