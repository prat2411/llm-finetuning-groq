"""Simple evaluation metrics in plain Python."""

from statistics import mean, median


def compute_metrics(true_prices: list[float], predictions: list[float | None]) -> dict:
    """Compare predictions with true prices.

    A prediction of None means "no usable answer". Those items are left out of
    the error numbers but counted in n_skipped, so nothing is hidden.
    """
    if len(true_prices) != len(predictions):
        raise ValueError("true_prices and predictions must have the same length")

    pairs = [(t, p) for t, p in zip(true_prices, predictions) if p is not None]
    result = {
        "n_items": len(true_prices),
        "n_skipped": len(true_prices) - len(pairs),
        "mae": None,
        "median_abs_error": None,
        "pct_within_20": None,
    }
    if not pairs:
        return result

    errors = [abs(p - t) for t, p in pairs]
    close = [abs(p - t) <= 0.20 * t for t, p in pairs]

    result["mae"] = round(mean(errors), 2)  # average error in dollars
    result["median_abs_error"] = round(median(errors), 2)  # not pulled up by a few huge misses
    result["pct_within_20"] = round(100 * sum(close) / len(close), 1)
    return result
