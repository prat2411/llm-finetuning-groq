"""Compare the base model and the fine-tuned model on the same frozen test items.

Run from the project root, on the GPU:  python -m train.evaluate
"""

import json

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer

import config
from pricer.parsing import parse_price
from pricer.results import save_results
from train.train_lora import load_quantized_model

BATCH_SIZE = 16
MAX_NEW_TOKENS = 8  # a price is only a few tokens long


def generate_answers(model, tokenizer, prompts: list[str]) -> list[str]:
    """Return the text that the model writes after each prompt."""
    answers = []
    for start in range(0, len(prompts), BATCH_SIZE):
        batch = tokenizer(
            prompts[start : start + BATCH_SIZE], return_tensors="pt", padding=True
        ).to(model.device)
        with torch.no_grad():
            # do_sample=False is greedy decoding: the same input gives the same price.
            output = model.generate(
                **batch,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = output[:, batch["input_ids"].shape[1] :]
        answers += tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return answers


def evaluate(model, tokenizer, items: list[dict], file_name: str, info: dict):
    answers = generate_answers(model, tokenizer, [item["prompt"] for item in items])
    predictions = [
        {
            "title": item["title"],
            "true_price": item["price"],
            "prediction": parse_price(answer),
            "raw_answer": answer,
        }
        for item, answer in zip(items, answers)
    ]
    results = save_results(config.RESULTS_DIR / file_name, info, predictions)
    print(file_name, results["metrics"])


def main():
    config.require_env("HF_USER")
    token = config.require_env("HF_TOKEN")

    items = load_dataset(config.DATASET_REPO, split="test", token=token).to_list()
    # Save the same items to a file, so the Groq baseline needs no Hugging Face packages.
    config.TEST_ITEMS_FILE.write_text(
        json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Left padding: all prompts end at the same place, where the new tokens start.
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL, padding_side="left")
    model = PeftModel.from_pretrained(load_quantized_model(), config.ADAPTER_REPO, token=token)
    model.eval()

    # One loaded model, adapter off and then on: the adapter is the only difference.
    with model.disable_adapter():
        evaluate(model, tokenizer, items, "base_model.json", {"model_id": config.BASE_MODEL})
    evaluate(
        model,
        tokenizer,
        items,
        "finetuned.json",
        {"model_id": config.BASE_MODEL, "adapter_repo": config.ADAPTER_REPO},
    )


if __name__ == "__main__":
    main()
