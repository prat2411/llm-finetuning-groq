import json
from datetime import date
from pathlib import Path

from pricer.metrics import compute_metrics

RESULT_FILES = {
    "base_model.json": "Base model",
    "finetuned.json": "Fine-tuned (QLoRA)",
    "groq_baseline.json": "Groq baseline",
}


def save_results(path: Path, info: dict, predictions: list[dict]) -> dict:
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
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
