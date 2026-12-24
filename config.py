import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

HF_USER = os.getenv("HF_USER", "").strip()
DATASET_REPO = f"{HF_USER}/price-estimator-data"
ADAPTER_REPO = f"{HF_USER}/price-estimator-lora"

SOURCE_DATASET = "ed-donner/items_lite"
SEED = 42
N_TRAIN, N_VALIDATION, N_TEST = 8000, 500, 200
MIN_PRICE, MAX_PRICE = 1, 999

BASE_MODEL = "Qwen/Qwen2.5-1.5B"
GROQ_MODEL = "openai/gpt-oss-20b"

MAX_LENGTH = 384
MAX_STEPS = 500

ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
TEST_ITEMS_FILE = ROOT / "data" / "test_items.json"


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(f"{name} is not set. Add it to .env (see .env.example) or to Colab Secrets.")
    return value
