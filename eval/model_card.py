"""Write MODEL_CARD.md and the README results table from results/*.json.

No number is typed by hand. A run that has not happened yet shows "TBD".

Run from the project root:  python -m eval.model_card
Upload to the Hub as well:  python -m eval.model_card --upload
(the upload needs: pip install huggingface-hub)
"""

import argparse

import config
from pricer.results import RESULT_FILES, load_json

TBD = "TBD after training run"
START, END = "<!-- RESULTS START -->", "<!-- RESULTS END -->"


def results_table(results_dir) -> str:
    """Markdown table comparing the three models."""
    lines = [
        "| Model | MAE | Median error | Within 20% | Test items | Skipped | Date |",
        "|---|---|---|---|---|---|---|",
    ]
    for file_name, label in RESULT_FILES.items():
        results = load_json(results_dir / file_name)
        if results is None or results["metrics"]["mae"] is None:
            lines.append(f"| {label} | {TBD} | | | | | |")
            continue
        m = results["metrics"]
        lines.append(
            f"| {label}: `{results['model_id']}` | ${m['mae']:.2f} | ${m['median_abs_error']:.2f} "
            f"| {m['pct_within_20']}% | {m['n_items']} | {m['n_skipped']} | {results['date']} |"
        )
    return "\n".join(lines)


def training_section(log: dict | None) -> str:
    if log is None:
        return TBD
    eval_losses = [row["eval_loss"] for row in log["history"] if "eval_loss" in row]
    lora = log["lora"]
    return f"""- Method: QLoRA (4-bit NF4 base model, fp16 compute) with TRL `SFTTrainer`
- Loss: only on the completion (the price)
- Training / validation examples: {log['n_train']:,} / {log['n_validation']:,}
- Steps: {log['steps']}, batch size {log['batch_size']} x {log['gradient_accumulation']} gradient accumulation
- Learning rate: {log['learning_rate']}, max length: {log['max_length']} tokens
- LoRA: r={lora['r']}, alpha={lora['lora_alpha']}, dropout={lora['lora_dropout']}, modules: {', '.join(lora['target_modules'])}
- Trainable parameters: {log['trainable_parameters']:,} of {log['total_parameters']:,}
- Hardware and time: {log['gpu']}, {log['train_minutes']} minutes
- Last validation loss: {f'{eval_losses[-1]:.4f}' if eval_losses else 'not recorded'}
- Date: {log['date']}"""


def build_card(results_dir) -> str:
    log = load_json(results_dir / "training_log.json")
    dataset = f"`{log['dataset_repo']}`" if log else TBD
    return f"""---
base_model: {config.BASE_MODEL}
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

A LoRA adapter for [{config.BASE_MODEL}](https://huggingface.co/{config.BASE_MODEL}) that predicts
a product's price in US dollars from its title and description. It is a learning project.
This repository holds only the adapter; the base model is downloaded separately.

## Training

{training_section(log)}

## Data

Dataset: {dataset}. It is a cleaned random sample of
[{config.SOURCE_DATASET}](https://huggingface.co/datasets/{config.SOURCE_DATASET}), which contains
Amazon product data. Only prices from ${config.MIN_PRICE} to ${config.MAX_PRICE} are kept.
The source dataset does not state a license.

## Results

All models were tested on the same held-out items. MAE is the average error in dollars (lower is
better). Skipped items had no usable answer and are not part of the error numbers.

{results_table(results_dir)}

## Intended use and limitations

- For learning and demos. Do not use it to set or check real prices.
- Trained on a small sample of Amazon products, in English, with US dollar prices.
- Prices change over time; the model only knows the prices in its training data.
- It always answers with a number, even for products it knows nothing about.
"""


def update_readme(readme: str, table: str) -> str:
    """Replace the text between the two markers."""
    before, rest = readme.split(START)
    _, after = rest.split(END)
    return f"{before}{START}\n{table}\n{END}{after}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upload", action="store_true", help="upload the card to the HF model repo")
    args = parser.parse_args()

    card_path = config.ROOT / "MODEL_CARD.md"
    card_path.write_text(build_card(config.RESULTS_DIR), encoding="utf-8")

    readme_path = config.ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    readme_path.write_text(
        update_readme(readme, results_table(config.RESULTS_DIR)), encoding="utf-8"
    )
    print("Updated MODEL_CARD.md and the README results table.")

    if args.upload:
        from huggingface_hub import HfApi

        config.require_env("HF_USER")
        HfApi(token=config.require_env("HF_TOKEN")).upload_file(
            path_or_fileobj=card_path, path_in_repo="README.md", repo_id=config.ADAPTER_REPO
        )
        print(f"Uploaded to https://huggingface.co/{config.ADAPTER_REPO}")


if __name__ == "__main__":
    main()
