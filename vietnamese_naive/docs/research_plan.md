# Research Plan – Vietnamese‑Capable Frontier Models

## 1. Problem Statement (Root Cause)
- **English‑bias in pre‑training:** Most large models are pre‑trained on massive English corpora (C4, Common Crawl). Vietnamese text appears ~3‑5% of tokens, leading to sub‑optimal token embeddings.
- **Tokenization:** Byte‑Pair Encoding (BPE) learned on English produces many rare Vietnamese tokens, increasing sequence length and diluting semantic signals.
- **Reasoning patterns:** Vietnamese uses topic‑comment structure, frequent pro‑dropping, and classifier nouns that are not modeled unless explicit data is provided.

## 2. overall Approach
| Phase | Objective | Key Methods | Expected Outcome |
|------|-----------|-------------|-----------------|
| **P1 Data Curation** | Build a high‑quality Vietnamese instruction + reasoning corpus (≈ 5 B tokens). | • Scrape Vietnamese Wikipedia, Open Vietnamese Gigaword, translated SQuAD, VietMMLU.<br>• Filter for fluency (language model perplexity < 15).<br>• Add code‑switching pairs (Vietnamese‑English) to preserve translation invariance. | Clean, balanced dataset with metadata (domain, difficulty). |
| **P2 Tokenizer Adaptation** | Create a bilingual BPE that treats Vietnamese as a first‑class language. | • Start from a base tokenizer (Gemma/ Llama).<br>• Add Vietnamese‑specific tokens via WordPiece fine‑tuning on the curated corpus.<br>• Freeze 80% of original vocab, learn 2 k new Vietnamese tokens. | Reduced OOV rate (< 2%) and shorter Vietnamese sequences. |
| **P3 Language‑Specific Adapters** | Inject Vietnamese knowledge without full re‑training. | • Insert LoRA layers (rank 64) after every transformer block.<br>• Train on Vietnamese instruction data while freezing base weights.<br>• Use *language‑conditional* scaling: a binary mask selects adapter based on detected language. | Small parameter overhead (≈ 5 % of model) and rapid adaptation (≤ 2 epochs). |
| **P4 Progressive Scale‑Up** | Validate that gains persist as model size grows. | • Start with 350 M param model (Gemma‑2b‑it).<br>• Incrementally increase to 1.3 B, 5 B, 27 B using the same adapter recipe.<br>• Track performance on held‑out Vietnamese benchmark. | Empirical curve of performance vs. parameter count, showing Vietnamese parity at each scale. |
| **P5 Evaluation & Benchmarking** | Rigorous, reproducible comparison with English‑only and multilingual baselines. | • **Primary benchmarks:** VI‑MMLU, VI‑CoQA, Vietnamese SQuAD, Math‑Viet.<br>• **Secondary:** MMLU (English), AGIEval, HumanEval (code‑mixed).<br>• Metrics: Accuracy, Macro‑F1, Pass@1, Calibrated ECE.<br>• Statistical significance: bootstrap resampling 10 k samples, p‑value < 0.01. | Table of results with confidence intervals, enabling direct comparison. |
| **P6 Confidence Threshold** | Stop only when confidence > 0.99 that Vietnamese ≥ English. | • Bayesian hierarchical model comparing per‑question accuracy.<br>• Posterior probability that Δaccuracy ≥ 0 is computed.<br>• If Pr(Δ ≥ 0 \| data) > 0.99, declare acceptance. | Guarantees rigorous statistical before conference submission. |

## 3. Milestones & Timeline (18 months)
| Month | Milestone |
|------|-----------|
| 1‑3 | Data collection, cleaning, licensing; release of `data/processed`.
| 4‑6 | Tokenizer adaptation; publish *Tokenizer* paper snippet.
| 7‑9 | LoRA adapter training on 350 M model; preliminary VI‑MMLU results.
| 10‑12 | Scale to 1.3 B; run full benchmark suite; compute Bayesian confidence.
| 13‑15 | Scale to 5 B and 27 B (partner compute); finalize confidence >0.99.
| 16‑18 | Write manuscript, camera‑ready, submit to **NeurIPS**, **ICML**, or **ACL** (A* track).

## 4. Reproducibility Checklist
- [ ] All random seeds fixed (Python `random`, NumPy, PyTorch, CUDA).
- [ ] MLflow experiment tracker logs every run (data version, tokenizer hash, LoRA init).
- [ ] Dockerfile provided (`docker build -t vietnamese-naive .`).
- [ ] `requirements.txt` with exact package versions.
- [ ] Checksums (SHA256) for all released datasets and model checkpoints.
- [ ] Evaluation scripts parameterized; `--seed`, `--model_path`, `--benchmark` flags.
- [ ] Continuous Integration (GitHub Actions) runs a smoke test (train 1 epoch on 350 M model) on every PR.

## 5. Success Criteria (Confidence > 0.99)
- Vietnamese‑language accuracy on VI‑MMLU ≥ English‑language accuracy on MMLU (within ±1 %).
- Bayesian posterior Pr[Δ ≥ 0] > 0.99.
- No > 5 % increase in inference latency relative to English‑only baseline.
- Adapter size ≤ 5 % of total parameters.
