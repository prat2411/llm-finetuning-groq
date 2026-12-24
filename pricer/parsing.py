import re

NUMBER = r"(\d[\d,]*(?:\.\d+)?)"


def parse_price(text: str) -> float | None:
    if not text:
        return None

    match = re.search(r"\$\s*" + NUMBER, text) or re.search(NUMBER, text)
    if match is None:
        return None
    return float(match.group(1).replace(",", ""))
