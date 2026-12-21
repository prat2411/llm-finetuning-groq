"""Turn a model's text answer into a number."""

import re

# Digits, optional thousands commas, optional decimals: 45 / 1,299.99 / 12.5
NUMBER = r"(\d[\d,]*(?:\.\d+)?)"


def parse_price(text: str) -> float | None:
    """Return the price found in text, or None when there is no number.

    None (not 0.0) matters: a fake price of 0 would look like a real, very bad
    prediction and would distort the average error.
    """
    if not text:
        return None

    # Prefer a number with a dollar sign: "a 2-pack for $15" means 15, not 2.
    match = re.search(r"\$\s*" + NUMBER, text) or re.search(NUMBER, text)
    if match is None:
        return None
    return float(match.group(1).replace(",", ""))
