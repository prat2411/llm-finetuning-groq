# Product price estimator: fine-tuning a small LLM with QLoRA

[![CI](https://github.com/prat2411/LLM-FineTuning-Groq/actions/workflows/ci.yml/badge.svg)](https://github.com/prat2411/LLM-FineTuning-Groq/actions/workflows/ci.yml)

Can a small open language model learn to guess a product's price from its title and description?
This project fine-tunes [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) on a free Google
Colab GPU and compares it with the same model before training and with a larger model hosted on Groq.

The idea of predicting prices from product descriptions comes from a course example (Ed Donner's
LLM engineering course), and the source data is his public dataset.

**Result:** after about 15 minutes of training on a free T4 GPU, the average error on 200 unseen products
fell from $173.55 to $66.98. The Groq comparison has not been run yet.

- **[Live demo](https://llm-finetuning-groq.streamlit.app/)**
- [Fine-tuned adapter on Hugging Face](https://huggingface.co/Prats2425/price-estimator-lora)
- [Training notebook in Colab](https://colab.research.google.com/github/prat2411/LLM-FineTuning-Groq/blob/main/notebooks/colab_train.ipynb)

[![The live demo, showing the average error of each model](docs/demo.png)](https://llm-finetuning-groq.streamlit.app/)

## Results

All models get the same prompt text and the same 200 test products, which are never used in training.
The Groq model also gets a short instruction to reply with only a number.

<!-- RESULTS START -->
| Model | MAE | Median error | Within 20% | Test items | Skipped | Date |
|---|---|---|---|---|---|---|
| Base model: `Qwen/Qwen2.5-1.5B` | $173.55 | $62.31 | 13.0% | 200 | 0 | 2026-12-21 |
| Fine-tuned (QLoRA): `Qwen/Qwen2.5-1.5B` | $66.98 | $34.73 | 20.5% | 200 | 0 | 2026-12-21 |
| Groq baseline | TBD (not run yet) | | | | | |
<!-- RESULTS END -->

**What this shows**

- Fine-tuning helped a lot: the average error fell by about 61%, and the median error from $62.31 to $34.73.
- It is still a rough guesser. Only about 1 in 5 predictions is within 20% of the true price.
- It plays safe. It never guessed above $500, so it is far too low on the most expensive products.
- Only 4.4 million LoRA parameters were trained, 0.28% of the model.

**How to read the table**

- **MAE**: the average error in dollars. Lower is better.
- **Within 20%**: how many predictions are at most 20% away from the true price.
- **Skipped**: items without a usable answer. They are counted, not hidden.

`python -m eval.model_card` writes this table from the files in [results/](results/).

## LoRA and QLoRA in short

**LoRA** keeps the original model frozen and trains only small extra matrices (an "adapter") next to
its attention layers. That means far fewer numbers to train, and a small file to share instead of a
full model.

**QLoRA** is LoRA on top of a model that is loaded in 4 bits instead of 16. The frozen model then
needs about a quarter of the memory, which leaves room to train on a free GPU.

## How it works

```text
Amazon product data (Hugging Face)
        |  data/prepare_data.py      clean, 8,000 train / 500 validation / 200 test
        v
QLoRA training on a Colab T4
        |  train/train_lora.py       pushes the adapter to the Hugging Face Hub
        v
Evaluation on the 200 test items
        |  train/evaluate.py         base model and fine-tuned model
        |  eval/groq_baseline.py     Groq model
        v
results/*.json  ->  README table, model card, Streamlit demo
```

| Path | What it does |
|---|---|
| `config.py` | All settings |
| `pricer/` | Prompt, price parsing, metrics, result files, Groq call |
| `streamlit_app.py` | The demo |
| `eval/model_card.py` | Writes the model card and the results table |
| `tests/` | Tests that need no GPU, network or API key |

## Run the demo on your computer

Needs Python 3.11 or newer.

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

For the "Try it" tab, copy `.env.example` to `.env` and add a free
[Groq API key](https://console.groq.com/keys).

## Run the tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

## Train it again

1. Open the [notebook in Colab](https://colab.research.google.com/github/prat2411/LLM-FineTuning-Groq/blob/main/notebooks/colab_train.ipynb)
   and choose **Runtime -> Change runtime type -> T4 GPU**.
2. Add `HF_TOKEN` (write access) and `HF_USER` under Secrets, then choose **Runtime -> Run all**.
3. Unzip the downloaded `results.zip` in the project folder.
4. Run the Groq baseline: `python -m eval.groq_baseline`. Groq's published limit is 100 requests per
   day for this model, so it can take two days. Run it again and it continues where it stopped.
5. Update the table and the model card: `python -m eval.model_card`.
   Add `--upload` to publish the card (needs `pip install huggingface-hub`).

## Limitations

- The demo's "Try it" tab uses the Groq model, not the fine-tuned one. The free demo server has no
  GPU, and Groq does not host this adapter.
- It is trained on a small sample of Amazon products, in English, with prices from $1 to $999.
- Prices change over time, and a description often does not contain what decides the price.
- 200 test items is a small test set, so small differences between models may be chance.
- The source dataset does not state a license, so the prepared dataset is private by default.
