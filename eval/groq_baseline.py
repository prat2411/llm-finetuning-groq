"""Run a Groq model on the same test items. Needs no GPU, only GROQ_API_KEY.

Run from the project root:  python -m eval.groq_baseline

Groq lists 100 requests per day for this model, and we have 200 items. So the
script saves after every answer. When the daily limit is reached, run it again
the next day: it continues where it stopped.
"""

import json
import time

from groq import Groq

import config
from pricer.groq_price import ask_groq
from pricer.parsing import parse_price
from pricer.results import load_json, save_results

SECONDS_BETWEEN_CALLS = 6.5  # the listed limit is 10 requests per minute
STOP_AFTER = 3  # this many rate-limited items in a row = the daily limit is used up


def start_predictions(items: list[dict], old_results: dict | None) -> list[dict]:
    """One entry per test item; answers from an earlier run are kept."""
    predictions = [
        {"title": i["title"], "true_price": i["price"], "prediction": None, "raw_answer": None}
        for i in items
    ]
    if old_results is None or old_results["model_id"] != config.GROQ_MODEL:
        return predictions
    old = old_results["predictions"]
    same_test_set = [p["title"] for p in old] == [p["title"] for p in predictions]
    return old if same_test_set else predictions


def run_baseline(client, items: list[dict], predictions: list[dict], save) -> None:
    """Fill in the missing predictions and call save() after each answer."""
    limited_in_a_row = 0
    for item, prediction in zip(items, predictions):
        if prediction["raw_answer"] is not None:
            continue  # already answered in an earlier run

        answer = ask_groq(client, config.GROQ_MODEL, item["prompt"])
        if answer is None:
            limited_in_a_row += 1
            if limited_in_a_row == STOP_AFTER:
                break
        else:
            limited_in_a_row = 0
            prediction["raw_answer"] = answer
            prediction["prediction"] = parse_price(answer)
            save()
        time.sleep(SECONDS_BETWEEN_CALLS)


def main():
    client = Groq(api_key=config.require_env("GROQ_API_KEY"), max_retries=0)
    items = load_json(config.TEST_ITEMS_FILE)
    if items is None:
        raise SystemExit("data/test_items.json is missing. Run the Colab notebook first.")

    path = config.RESULTS_DIR / "groq_baseline.json"
    predictions = start_predictions(items, load_json(path))

    def save():
        return save_results(path, {"model_id": config.GROQ_MODEL}, predictions)

    run_baseline(client, items, predictions, save)

    print(json.dumps(save()["metrics"], indent=2))
    missing = sum(p["raw_answer"] is None for p in predictions)
    if missing:
        print(f"{missing} items have no answer yet (rate limit). Run this again tomorrow.")


if __name__ == "__main__":
    main()
