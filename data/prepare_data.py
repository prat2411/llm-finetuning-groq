"""Build the train / validation / test splits and push them to the Hugging Face Hub.

Run from the project root:  python -m data.prepare_data
"""

import argparse
from statistics import median

import config
from pricer.prompts import build_prompt


def clean_description(summary: str) -> str:
    """Drop the summary's own 'Title:' line (we have the real title) and join the rest."""
    lines = [line.strip() for line in summary.splitlines()]
    return " ".join(line for line in lines if line and not line.startswith("Title:"))


def is_usable(title: str, description: str, price: float | None) -> bool:
    """Keep only rows the model can really learn from."""
    # $1-$999: a missing or zero price is a data error, and a handful of very
    # expensive items would dominate the average error.
    if price is None or not config.MIN_PRICE <= price <= config.MAX_PRICE:
        return False
    # Very short text says too little about the product.
    if len(title) < 5 or len(description) < 50:
        return False
    # A dollar sign in the text may give the answer away.
    return "$" not in title + description


def make_example(title: str, description: str, price: float) -> dict:
    return {
        "title": title,
        "description": description,
        "prompt": build_prompt(title, description),
        # Trained on whole dollars: cents (.99, .95) are mostly noise.
        # The exact price is kept and used for the metrics.
        "completion": str(round(price)),
        "price": price,
    }


def select_examples(rows, n: int, seen_titles: set[str]) -> list[dict]:
    """Take the first n usable rows whose title was not used before."""
    examples = []
    for row in rows:
        title = (row["title"] or "").strip()
        description = clean_description(row["summary"] or "")
        if title.lower() in seen_titles or not is_usable(title, description, row["price"]):
            continue
        seen_titles.add(title.lower())
        examples.append(make_example(title, description, row["price"]))
        if len(examples) == n:
            break
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", action="store_true", help="make the Hub dataset public")
    parser.add_argument("--force", action="store_true", help="rebuild it even if it already exists")
    args = parser.parse_args()

    # Imported here so the tests can use the functions above without these packages.
    from datasets import Dataset, DatasetDict, load_dataset
    from huggingface_hub import HfApi

    config.require_env("HF_USER")
    token = config.require_env("HF_TOKEN")

    # The test split must stay frozen, so never rebuild it by accident.
    if HfApi(token=token).repo_exists(config.DATASET_REPO, repo_type="dataset") and not args.force:
        print(f"{config.DATASET_REPO} already exists, nothing to do.")
        return

    source = load_dataset(config.SOURCE_DATASET)
    seen_titles = set()  # shared, so no test product can also appear in training
    splits = {}
    for name, n in [
        ("test", config.N_TEST),
        ("validation", config.N_VALIDATION),
        ("train", config.N_TRAIN),
    ]:
        rows = source[name].shuffle(seed=config.SEED)
        splits[name] = select_examples(rows, n, seen_titles)
        prices = [example["price"] for example in splits[name]]
        print(
            f"{name}: {len(prices)} rows, price min ${min(prices):.2f}, "
            f"median ${median(prices):.2f}, max ${max(prices):.2f}"
        )

    print("\nExample:\n" + splits["train"][0]["prompt"] + splits["train"][0]["completion"])

    dataset = DatasetDict({name: Dataset.from_list(rows) for name, rows in splits.items()})
    dataset.push_to_hub(config.DATASET_REPO, private=not args.public, token=token)
    print(f"\nPushed to https://huggingface.co/datasets/{config.DATASET_REPO}")


if __name__ == "__main__":
    main()
