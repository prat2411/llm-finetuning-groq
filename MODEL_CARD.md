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

TBD after training run

## Data

Dataset: TBD after training run. It is a cleaned random sample of
[ed-donner/items_lite](https://huggingface.co/datasets/ed-donner/items_lite), which contains
Amazon product data. Only prices from $1 to $999 are kept.
The source dataset does not state a license.

## Results

All models were tested on the same held-out items. MAE is the average error in dollars (lower is
better). Skipped items had no usable answer and are not part of the error numbers.

| Model | MAE | Median error | Within 20% | Test items | Skipped | Date |
|---|---|---|---|---|---|---|
| Base model | TBD after training run | | | | | |
| Fine-tuned (QLoRA) | TBD after training run | | | | | |
| Groq baseline | TBD after training run | | | | | |

## Intended use and limitations

- For learning and demos. Do not use it to set or check real prices.
- Trained on a small sample of Amazon products, in English, with US dollar prices.
- Prices change over time; the model only knows the prices in its training data.
- It always answers with a number, even for products it knows nothing about.
