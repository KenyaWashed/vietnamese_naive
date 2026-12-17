# Vietnamese Frontier Models (VFM) Research Project

**Goal:** Develop a pipeline to enable small-to-large frontier language models (e.g., Claude, Gemini) to understand and reason in Vietnamese *as well as or better than* English, without losing linguistic nuance or requiring translation that discards context.

**Core Philosophy:**
1. **Root-cause analysis:** The performance drop for Vietnamese stems from (a) scarcity of high‑quality Vietnamese instruction data, (b) tokenization mismatch, and (c) language‑specific reasoning patterns not captured by English‑centric training.
2. **Data‑first, model‑second:** We construct a carefully curated, balanced multilingual corpus that preserves Vietnamese syntax, semantics, and cultural context.
3. **Progressive architecture scaling:** Starting from small models (e.g., 350M params) we incrementally increase capacity while using language‑specific adapters (LoRA/AdapterHub) that inject Vietnamese knowledge.
4. **Reproducible & Mathematical:** Every experiment is seeded, logged with MLflow, and evaluated with statistically rigorous metrics. The pipeline is fully runnable from scratch.

## Project Structure
```
vietnamese_naive/
├─ docs/            # In‑depth papers, math notes, benchmark results
├─ scripts/
│  ├─ prepare_data.py      # Data collection & cleaning
│  ├─ train_model.py       # Training loop with LoRA
│  ├─ evaluate.py          # Evaluation harness
│  └─ benchmark.py         # Comparison with open‑source models
├─ data/                  # Processed datasets (Vietnamese, English, Code‑switch)
├─ models/                # Checkpoints (placeholder)
└─ README.md
```

## Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download raw corpora (Vietnamese Wikipedia, OpenSubtitles, etc.)
python scripts/prepare_data.py --raw_dir data/raw --out_dir data/processed

# 3. Train a small multilingual model with Vietnamese LoRA
python scripts/train_model.py --model_name "google/gemma-2b-it" \
                              --lora_rank 64 \
                              --epochs 3 \
                              --seed 42

# 4. Evaluate on Vietnamese benchmark
python scripts/evaluate.py --model_path runs/vietnamese-gemma-2b \
                           --benchmark vi_mmlu

# 5. Run full benchmark suite against Gemma, Claude, Gemini
python scripts/benchmark.py --models runs/* --benchmarks mmlu,vi_mmlu
```