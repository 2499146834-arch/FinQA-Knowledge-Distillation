# Qwen 2.5 7B — Knowledge Distillation for FinQA

[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--7B--Instruct-blue)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
[![Task](https://img.shields.io/badge/Task-FinQA%20Numerical%20Reasoning-green)](https://arxiv.org/abs/2109.00122)
[![Best Accuracy](https://img.shields.io/badge/Best%20Accuracy-65.39%25-brightgreen)]()
[![Method](https://img.shields.io/badge/Method-Knowledge%20Distillation%20%2B%20LoRA-orange)]()

Systematic exploration of **knowledge distillation** from strong teacher reasoning traces into **Qwen 2.5 7B** via LoRA fine-tuning, targeting the FinQA financial numerical reasoning benchmark. Compare three distillation targets — answer-only, chain-of-thought, and executable program — to measure how reasoning structure in training data impacts downstream accuracy.

**Best: 65.39%** (V3 program distillation) vs 21.97% raw baseline | **Test set: 1,147 questions** | **GPU: RTX 5060 Ti 8GB**

---

## Background

**FinQA** (Chen et al., EMNLP 2021) is a numerical reasoning benchmark over financial reports. Each question requires reading a table and surrounding text, then performing arithmetic computations (sum, difference, ratio, percentage change, etc.) to arrive at a numeric answer. The dataset tests a model's ability to:

1. **Locate** relevant numbers in unstructured financial text and tables
2. **Select** the correct arithmetic operations
3. **Execute** multi-step computations accurately

The raw Qwen 2.5 7B Instruct model achieves only **21.97%** zero-shot on FinQA's test set, barely above random guessing on a numeric task. This project investigates whether knowledge distillation from a strong teacher can close this gap.

---

## Approach

### Core Idea

Instead of fine-tuning on (question, answer) pairs, we distill the **teacher's reasoning process** into the student model. The hypothesis: richer supervision signals lead to better generalization.

```
FinQA Train Set (8,251 examples)
        │
        ▼
Teacher Model (generates reasoning traces)
        │
        ├─→ Answer only ────────────→ V1 Training Data ──→ V1 LoRA Adapter
        ├─→ Chain-of-Thought ────────→ V2 Training Data ──→ V2 LoRA Adapter
        └─→ Program + Answer ────────→ V_gt Training Data ─→ V_gt LoRA Adapter

V3: Independently trained on cloud GPU with higher LoRA rank (r=16),
    4-bit quantization, and a refined 1,262-sample program distillation subset.
    Achieves best accuracy (65.39%).
```

### Three Distillation Targets

| Variant | Training Signal | Example Output |
|---------|----------------|---------------|
| **V1** (Answer-only) | `<answer>42.3</answer>` | Bare number, no reasoning |
| **V2** (Chain-of-Thought) | Step 1: ... Step 2: ... `<answer>42.3</answer>` | Natural language reasoning |
| **V_gt** (Program + Answer) | `Program: subtract(250, 180), divide(#0, 180)` + `<answer>0.389</answer>` | Executable DSL program |

The **FinQA DSL** is a simple arithmetic language:

```
add(a, b)       → a + b
subtract(a, b)  → a - b
multiply(a, b)  → a × b
divide(a, b)    → a ÷ b
#0, #1, ...     → reference to previous result
```

Program supervision forces the model to learn the computation structure explicitly — which numbers to use, which operations to apply, and in what order.

---

## Training Methodology

V1 / V2 / V_gt trained locally with **LLaMA-Factory**. V3 trained independently on cloud GPU with different settings (see below).

### V1 / V2 / V_gt

| Hyperparameter | Value |
|---------------|-------|
| Base Model | Qwen 2.5 7B Instruct |
| Fine-tuning | LoRA (rank=8, alpha=16, dropout=0) |
| Optimizer | AdamW (lr=2e-4) |
| Schedule | Cosine decay, no warmup |
| Epochs | 3 |
| Batch Size | 1 per device × 8 grad accum = effective 8 |
| Precision | bf16 |
| Max Sequence | 1024 tokens |
| Trainable Params | ~0.5% of 7B (~35M) |

### V3 (cloud GPU)

| Hyperparameter | Value |
|---------------|-------|
| Base Model | Qwen 2.5 7B Instruct |
| Fine-tuning | LoRA (rank=16, alpha=32, dropout=0.05) |
| Optimizer | AdamW (lr=2e-4) |
| Schedule | Cosine decay, warmup 20 steps |
| Epochs | 3 |
| Batch Size | 2 per device × 8 grad accum = effective 16 |
| Precision | bf16 + 4-bit quantization (QLoRA) |
| Max Sequence | 2048 tokens |
| Trainable Params | ~0.92% of 7B (~40M) |
| Training Data | 1,262 samples (refined program distillation subset) |
| Seed | 42 |
| Gradient Checkpointing | Enabled |

### Training Commands

```bash
# 1. Prepare training data
python V1/convert_v1.py.py      # → data/v1_answer_train.json
python V2/convert_v2.py.py      # → data/v2_cot_train.json
python V_gt/convert_v_gt.py     # → data/v_gt_train.json

# 2. Launch LLaMA-Factory training (example for V_gt)
llamafactory-cli train \
    --model_name_or_path hf_cache \
    --dataset finqa_v_gt \
    --dataset_dir data \
    --finetuning_type lora \
    --lora_rank 8 --lora_alpha 16 \
    --learning_rate 2e-4 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --bf16 \
    --output_dir output/finqa_v_gt
```

V_gt training took **~18 hours** on a single RTX 5060 Ti (final train loss: 0.233).

---

## Results

### Accuracy Comparison

| Version | Method | Accuracy | Δ vs Baseline |
|---------|--------|----------|---------------|
| **Baseline** | Raw Qwen 2.5 7B zero-shot | 21.97% | — |
| **V0.5** | Few-shot (2 hand-picked examples) | 27.72% | +5.7 |
| **V1** | LoRA — Answer-only distillation | 27.72% | +5.7 |
| **V2** | LoRA — CoT distillation | 40.45% | +18.5 |
| **V_gt** | LoRA — Program + Answer fine-tune | 58.06% | +36.1 |
| **V3** | LoRA (r=16) — Program distillation (cloud GPU) | **65.39%** | **+43.4** |

### V3 Breakdown by Problem Difficulty

| Steps | Count | Accuracy |
|-------|-------|----------|
| 1-step | 654 | **69.88%** |
| 2-step | 409 | **65.28%** |
| 3+-step | 84 | 30.95% |
| **Overall** | **1,147** | **65.39%** |

V3 handles single and dual-step problems well, but accuracy drops sharply on 3+-step compositional reasoning — a 38-point gap from 1-step to 3+-step reveals that multi-hop numerical reasoning remains the core challenge.

### Key Findings

1. **Reasoning structure is everything.** V1 (answer-only, 27.72%) performs identically to few-shot prompting — distilling bare answers adds no value beyond what the base model already knows. The model needs to learn *how to think*, not just *what to output*.

2. **CoT is a middle ground.** V2 (40.45%) shows that natural language reasoning transfers better than bare answers, but the free-form text format introduces inconsistency — the model sometimes generates correct reasoning with wrong arithmetic, or vice versa.

3. **Program supervision is decisive.** V_gt (58.06%) and V3 (65.39%) demonstrate that structured program generation, where the model outputs executable DSL operations, dramatically outperforms free-form reasoning. The constrained format reduces the output space and enforces computational correctness.

4. **Distillation beats prompting by a wide margin.** Even the worst LoRA variant (V1) matches the best few-shot prompt, and the best variant (V3) is 2.4× better than few-shot.

5. **Multi-step is the hardest remaining challenge.** V3 achieves 69.88% on 1-step and 65.28% on 2-step, but drops to 30.95% on 3+-step — a 38-point gap. The model struggles to chain more than two arithmetic operations reliably, mirroring the teacher's weakness (DeepSeek-chat: 47.60% on 3+-step, GPT-4o: 34.13%).

---

## Project Structure

```
├── baseline/                              # Raw Qwen 2.5 7B zero-shot
│   ├── run_baseline.py                    # Load model → generate → extract answer → score
│   └── baseline_results.json
│
├── V0.5/                                  # Few-shot prompting (no fine-tuning)
│   ├── run_v0_5_fewshot_eval.py
│   └── v0_5_fewshot_results.json
│
├── V1/                                    # Answer-only distillation
│   ├── convert_v1.py.py                   # teacher_data.jsonl → v1_answer_train.json
│   ├── run_v1_eval.py                     # Load V1 LoRA → evaluate
│   └── v1_answer_results.json
│
├── V2/                                    # Chain-of-Thought distillation
│   ├── convert_v2.py.py
│   ├── run_v2_eval.py
│   └── v2_cot_results.json
│
├── V_gt/                                  # Program + Answer fine-tune
│   ├── convert_v_gt.py                    # FinQA train.json → v_gt_train.json
│   ├── run_v_gt_eval.py
│   └── v_gt_results.json
│
├── V3/                                    # Program distillation (cloud GPU, best: 65.39%)
│   ├── run_v3_eval.py                     # V3 evaluation script
│   └── v3_program_results.json            # 65.39% on FinQA test set
│
├── output/                                # Trained LoRA adapter configs
│   ├── finqa_v1_answer/                   # V1 adapter (~77 MB weights ↓)
│   │   ├── adapter_config.json
│   │   └── training_args.yaml
│   ├── finqa_v2_cot/                      # V2 adapter (~77 MB weights ↓)
│   ├── finqa_v_gt/                        # V_gt adapter (~77 MB weights ↓)
│   └── finqa_v3/                          # V3 adapter (~154 MB weights ↓, cloud GPU)
│       ├── adapter_config.json
│       └── train_summary.json
│
├── data/                                  # Training data (Alpaca format)
│   ├── dataset_info.json                  # LLaMA-Factory dataset registry
│   ├── v1_answer_train.json
│   ├── v2_cot_train.json
│   └── v_gt_train.json
│
├── teacher_data.jsonl                     # Teacher model reasoning traces
│
└── docs/                                  # Reports
    └── FinQA_实验报告.docx
```

---

## Quick Start

### Dependencies

```bash
pip install torch transformers peft accelerate bitsandbytes
```

### Requirements

- **GPU**: >=8 GB VRAM (RTX 5060 Ti or better)
- **Base model**: Qwen 2.5 7B Instruct weights in `hf_cache/` ([HuggingFace](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct))
- **FinQA dataset**: `train.json` / `test.json` from the [official release](https://github.com/czyssrs/FinQA)
- **LoRA weights**: Download from the links below and place in `output/`

### Download LoRA Weights

Weights are not tracked in Git. Download and extract to the corresponding `output/` subdirectory:

| Version | Size | Link |
|---------|------|------|
| V1 (answer-only) | ~77 MB | [Download](#) |
| V2 (chain-of-thought) | ~77 MB | [Download](#) |
| V_gt (program+answer) | ~77 MB | [Download](#) |
| V3 (program distillation, cloud GPU) | ~154 MB | [Download](#) |

> Upload to [HuggingFace Hub](https://huggingface.co/upload) or cloud drive and update links above.

### Evaluate a Pre-trained Adapter

```bash
# Raw baseline (no fine-tuning)
python baseline/run_baseline.py

# Few-shot baseline
python V0.5/run_v0_5_fewshot_eval.py

# LoRA adapter evaluations
python V1/run_v1_eval.py
python V2/run_v2_eval.py
python V_gt/run_v_gt_eval.py
```

### Train from Scratch

```bash
# Step 1: Prepare training data
python V1/convert_v1.py.py
python V2/convert_v2.py.py
python V_gt/convert_v_gt.py

# Step 2: Train with LLaMA-Factory
# Install: git clone https://github.com/hiyouga/LLaMA-Factory && cd LLaMA-Factory && pip install -e .
# Use the configs in output/*/training_args.yaml or run:
llamafactory-cli train \
    --model_name_or_path hf_cache \
    --dataset finqa_v_gt \
    --dataset_dir data \
    --finetuning_type lora \
    --lora_rank 8 \
    --lora_alpha 16 \
    --learning_rate 2e-4 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --bf16 \
    --output_dir output/finqa_v_gt

# Step 3: Evaluate
python V_gt/run_v_gt_eval.py
```

---

## Citation

FinQA dataset:

> Chen, Z., et al. "FinQA: A Dataset for Numerical Reasoning over Financial Data." EMNLP 2021.

Base model:

> Qwen 2.5 7B Instruct, Alibaba Cloud. 2024.
