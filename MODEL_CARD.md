---
base_model: Qwen/Qwen2.5-1.5B
library_name: peft
license: apache-2.0
language: en
pipeline_tag: text-generation
tags:
- lora
- qlora
- price-estimation
---

# Price estimator (LoRA adapter)

A LoRA adapter for [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) that predicts
a product's price in US dollars from its title and description. It is a learning project.
This repository holds only the adapter; the base model is downloaded separately.

## Training

- Method: QLoRA (4-bit NF4 base model, fp16 compute) with TRL `SFTTrainer`
- Loss: only on the completion (the price)
- Training / validation examples: 8,000 / 500
- Steps: 500, batch size 8 x 2 gradient accumulation
- Learning rate: 0.0002, max length: 384 tokens
- LoRA: r=16, alpha=32, dropout=0.05, modules: q_proj, k_proj, v_proj, o_proj
- Trainable parameters: 4,358,144 of 1,548,072,448
- Hardware and time: Tesla T4, 14.7 minutes
- Last validation loss: 1.4948
- Date: 2026-12-21

## Data

Dataset: `Prats2425/price-estimator-data`. It is a cleaned random sample of
[ed-donner/items_lite](https://huggingface.co/datasets/ed-donner/items_lite), which contains
Amazon product data. Only prices from $1 to $999 are kept.
The source dataset does not state a license.

## Results

All models were tested on the same held-out items. MAE is the average error in dollars (lower is
better). Skipped items had no usable answer and are not part of the error numbers.

| Model | MAE | Median error | Within 20% | Test items | Skipped | Date |
|---|---|---|---|---|---|---|
| Base model: `Qwen/Qwen2.5-1.5B` | $173.55 | $62.31 | 13.0% | 200 | 0 | 2026-12-21 |
| Fine-tuned (QLoRA): `Qwen/Qwen2.5-1.5B` | $66.98 | $34.73 | 20.5% | 200 | 0 | 2026-12-21 |
| Groq baseline | TBD (not run yet) | | | | | |

## Intended use and limitations

- For learning and demos. Do not use it to set or check real prices.
- Trained on a small sample of Amazon products, in English, with US dollar prices.
- Prices change over time; the model only knows the prices in its training data.
- It always answers with a number, even for products it knows nothing about.
