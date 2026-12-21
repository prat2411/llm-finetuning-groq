"""Read and write the results/*.json files. Every number we publish comes from them."""

import json
from datetime import date
from pathlib import Path

from pricer.metrics import compute_metrics

# File name -> label, in the order used by every table and chart.
RESULT_FILES = {
    "base_model.json": "Base model",
    "finetuned.json": "Fine-tuned (QLoRA)",
    "groq_baseline.json": "Groq baseline",
}


def save_results(path: Path, info: dict, predictions: list[dict]) -> dict:
    """Compute the metrics and save them with every single prediction.

    info: facts about the model, e.g. {"model_id": "..."}
    predictions: [{"title", "true_price", "prediction", "raw_answer", ...}, ...]
    """
    metrics = compute_metrics(
        [p["true_price"] for p in predictions],
        [p["prediction"] for p in predictions],
    )
    results = {
        **info,
        "date": date.today().isoformat(),
        "metrics": metrics,
        "predictions": predictions,
    }
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def load_json(path: Path):
    """Return the parsed file, or None if that run has not happened yet."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
