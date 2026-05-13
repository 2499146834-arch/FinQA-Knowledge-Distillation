# Qwen 2.5 7B — Knowledge Distillation for FinQA

[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--7B--Instruct-blue)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
[![Task](https://img.shields.io/badge/Task-FinQA%20Numerical%20Reasoning-green)](https://arxiv.org/abs/2109.00122)
[![Best Accuracy](https://img.shields.io/badge/Best%20Accuracy-65.39%25-brightgreen)]()
[![Method](https://img.shields.io/badge/Method-Knowledge%20Distillation%20%2B%20LoRA-orange)]()

**Knowledge distillation** from teacher reasoning traces into **Qwen 2.5 7B** via LoRA fine-tuning, targeting the FinQA numerical reasoning benchmark. Explores three distillation targets (answer-only, chain-of-thought, executable program) and combines the best LoRA adapter with deterministic program execution + self-consistency decoding.

**Best: 65.39% accuracy** (vs 21.97% raw baseline) | **FinQA test set: 1,147 questions** | **GPU: NVIDIA RTX 5060 Ti 8GB**

---

## Approach

```
Teacher (GPT-4 / strong LLM)
   │
   ├─→ Answer only ─────────────→ V1 LoRA (Answer Distill)
   ├─→ Chain-of-Thought ────────→ V2 LoRA (CoT Distill)
   └─→ Program + Answer ────────→ V_gt LoRA (GT Fine-tune)
                                      │
                                      ▼
                                  P0 Pipeline
                                  ├─ P0-1: Deterministic Program Executor
                                  └─ P0-2: Self-Consistency (N=5 voting)
```

Three distillation targets progressively encode richer reasoning structure:
- **V1 (Answer-only)**: Student learns to mimic final numeric answers — fast but shallow
- **V2 (Chain-of-Thought)**: Student learns step-by-step natural language reasoning
- **V_gt (Program + Answer)**: Student learns to generate executable DSL programs — most structured

The **P0 pipeline** wraps the V_gt LoRA adapter with a program executor (parse → deterministic compute) and self-consistency voting to further boost reliability.

---

## Results

| Version | Method | Accuracy | Notes |
|---------|--------|----------|-------|
| **Baseline** | Raw Qwen 2.5 7B (zero-shot) | 21.97% | No fine-tuning, no examples |
| **V0.5** | Few-shot prompting | 27.72% | 2 hand-picked examples, no LoRA |
| **V1** | Answer-only distillation | 27.72% | Learned to output numbers, no reasoning |
| **V2** | CoT distillation | 40.45% | Step-by-step reasoning emerges |
| **V_gt** | Program + Answer fine-tune | 58.06% | Structured program generation |
| **V3** | Program distillation (alternate) | **65.39%** | Best single-pass result |
| **P0 v2** | V_gt LoRA + Program Executor + SC@5 | 55.97% | Deterministic execution + voting |

### P0 v2 Breakdown by Problem Difficulty

| Steps | Count | Accuracy |
|-------|-------|----------|
| 1-step | 654 | 57.19% |
| 2-step | 409 | 58.44% |
| 3+-step | 84 | 34.52% |

> Program hit rate: 44.4% of generated outputs contain parseable programs.

---

## Project Structure

```
├── baseline/                              # Raw Qwen 2.5 7B zero-shot baseline
│   ├── run_baseline.py                    # Evaluation script
│   └── baseline_results.json              # Results
│
├── V0.5/                                  # Few-shot prompting (no fine-tuning)
│   ├── run_v0_5_fewshot_eval.py
│   └── v0_5_fewshot_results.json
│
├── V1/                                    # Answer-only distillation
│   ├── convert_v1.py.py                   # Training data preparation
│   ├── run_v1_eval.py                     # LoRA model evaluation
│   └── v1_answer_results.json
│
├── V2/                                    # Chain-of-Thought distillation
│   ├── convert_v2.py.py
│   ├── run_v2_eval.py
│   └── v2_cot_results.json
│
├── V3/                                    # Program distillation (alternate)
│   └── v3_program_results.json
│
├── V_gt/                                  # Ground-truth program+answer fine-tune
│   ├── convert_v_gt.py                    # Training data: program + answer format
│   ├── run_v_gt_eval.py
│   └── v_gt_results.json
│
├── P0/                                    # Production pipeline (P0 v2)
│   ├── run_p0_v2.py                       # Program executor + self-consistency
│   ├── p0_v2_summary.json                 # Summary metrics
│   ├── p0_v2_details.json                 # Per-question breakdown
│   ├── p0_v2_results.jsonl                # Full results
│   ├── generate_docx.py                   # Report generation
│   └── P0_实验说明报告.docx                # Experiment report
│
├── output/                                # LoRA adapter weights
│   ├── finqa_v1_answer/                   # V1 adapter (~80 MB)
│   ├── finqa_v2_cot/                      # V2 adapter (~80 MB)
│   └── finqa_v_gt/                        # V_gt adapter (~80 MB)
│
├── data/                                   # Training data (JSON)
│   ├── v1_answer_train.json
│   ├── v2_cot_train.json
│   └── v_gt_train.json
│
├── teacher_data.jsonl                     # Teacher model generation outputs
│
└── docs/                                   # Reports
    └── FinQA_实验报告.docx                 # Full experiment report
```

---

## Quick Start

### Requirements

```bash
pip install torch transformers peft accelerate bitsandbytes
```

- GPU with ≥8 GB VRAM (RTX 5060 Ti or equivalent)
- Qwen 2.5 7B Instruct weights in `hf_cache/` (download from HuggingFace)
- FinQA dataset (`train.json` / `test.json`) in `D:\FinQa\`

### Train a LoRA Adapter

```bash
# Using LLaMA-Factory or similar training framework:
# Each variant uses a different training data format:
#   V1: question → answer
#   V2: question → chain-of-thought → answer
#   V_gt: question → program + answer

# Training data preparation:
python V_gt/convert_v_gt.py
```

### Evaluate

```bash
# Run baseline (raw Qwen, no LoRA)
python baseline/run_baseline.py

# Run few-shot baseline
python V0.5/run_v0_5_fewshot_eval.py

# Run LoRA adapter evaluations
python V1/run_v1_eval.py
python V2/run_v2_eval.py
python V_gt/run_v_gt_eval.py

# Run P0 production pipeline (program executor + self-consistency)
python P0/run_p0_v2.py
```

### P0 Pipeline Configuration

```python
# In P0/run_p0_v2.py:
SELF_CONSISTENCY_N = 5     # Number of samples for majority voting
TEMPERATURE = 0.3           # Sampling temperature
MAX_NEW_TOKENS = 400         # Max generation length
MAX_CONTEXT_CHARS = 3400     # Max input context
```

---

## Key Findings

1. **Program supervision matters most**: V_gt (program + answer, 58.06%) dramatically outperforms V1 (answer-only, 27.72%). Teaching the model *how to compute* is more effective than teaching it *what to output*.

2. **CoT distillation provides intermediate gains**: V2 (CoT, 40.45%) bridges the gap — natural language reasoning is easier to learn than formal programs but more structured than bare answers.

3. **Deterministic execution is a double-edged sword**: P0 v2's program executor (55.97%) underperforms V_gt's raw output (58.06%) because only 44.4% of generated outputs contain parseable programs. When programs parse, execution is reliable; when they don't, the fallback path degrades.

4. **Self-consistency helps but can't rescue bad programs**: SC@5 voting stabilizes numeric outputs but can't fix fundamentally incorrect reasoning chains.

5. **Multi-step problems remain hard**: 3+ step accuracy (34.52%) is far below 1-2 step (~58%), indicating the model struggles with compositional reasoning.

---

## Related Repositories

- [Foundation-of-AI](https://github.com/2499146834-arch/Foundation-of-AI) — CNN image classification baseline
- [cats-vs-dogs](https://github.com/2499146834-arch/cats-vs-dogs) — MobileNetV2 transfer learning (98.98%)

---

## Citation

FinQA dataset: Chen et al., "FinQA: A Dataset for Numerical Reasoning over Financial Data", EMNLP 2021.
Base model: Qwen 2.5 7B Instruct (Alibaba Cloud, 2024).
