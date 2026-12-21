"""All settings in one place. Importing this file creates nothing on disk."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads .env on my laptop; does nothing in Colab or on Streamlit Cloud

# Where things live on the Hugging Face Hub
HF_USER = os.getenv("HF_USER", "").strip()
DATASET_REPO = f"{HF_USER}/price-estimator-data"
ADAPTER_REPO = f"{HF_USER}/price-estimator-lora"

# Data: 20,000 Amazon products with title, summary and price
SOURCE_DATASET = "ed-donner/items_lite"
SEED = 42
N_TRAIN, N_VALIDATION, N_TEST = 8000, 500, 200
MIN_PRICE, MAX_PRICE = 1, 999

# Models
BASE_MODEL = "Qwen/Qwen2.5-1.5B"  # open (no access request), Apache 2.0, fits a T4
GROQ_MODEL = "openai/gpt-oss-20b"

# Training
MAX_LENGTH = 384  # tokens; prompts are cut by characters so they stay below this
MAX_STEPS = 500  # 500 steps x 16 examples = 8,000 examples = one pass over the data

# Files
ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
TEST_ITEMS_FILE = ROOT / "data" / "test_items.json"


def require_env(name: str) -> str:
    """Return an environment variable or stop with a clear message."""
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(f"{name} is not set. Add it to .env (see .env.example) or to Colab Secrets.")
    return value
