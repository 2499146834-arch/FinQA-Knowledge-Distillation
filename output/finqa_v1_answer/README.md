---
library_name: peft
license: other
base_model: D:\Qwen 2.5 7B\hf_cache
tags:
- base_model:adapter:D:\Qwen 2.5 7B\hf_cache
- llama-factory
- lora
- transformers
pipeline_tag: text-generation
model-index:
- name: train_2026-04-21-01-26-27
  results: []
---

<!-- This model card has been generated automatically according to the information the Trainer had access to. You
should probably proofread and complete it, then remove this comment. -->

# train_2026-04-21-01-26-27

This model is a fine-tuned version of [D:\Qwen 2.5 7B\hf_cache](https://huggingface.co/D:\Qwen 2.5 7B\hf_cache) on the finqa_v1_answer dataset.

## Model description

More information needed

## Intended uses & limitations

More information needed

## Training and evaluation data

More information needed

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 0.0002
- train_batch_size: 1
- eval_batch_size: 8
- seed: 42
- gradient_accumulation_steps: 8
- total_train_batch_size: 8
- optimizer: Use OptimizerNames.ADAMW_TORCH with betas=(0.9,0.999) and epsilon=1e-08 and optimizer_args=No additional optimizer arguments
- lr_scheduler_type: cosine
- num_epochs: 3.0

### Training results



### Framework versions

- PEFT 0.17.1
- Transformers 4.57.1
- Pytorch 2.11.0+cu128
- Datasets 4.0.0
- Tokenizers 0.22.2