"""Tests for the prompt, the price parser, the metrics and the data cleaning."""

import pytest

from data.prepare_data import clean_description, is_usable, select_examples
from pricer.metrics import compute_metrics
from pricer.parsing import parse_price
from pricer.prompts import build_prompt


def test_prompt_format():
    assert build_prompt(" Desk lamp ", " LED, black ") == (
        "Estimate the price of this item in US dollars.\n"
        "Title: Desk lamp\n"
        "Description: LED, black\n\n"
        "Price: $"
    )


def test_prompt_without_description():
    assert "Description: No description provided" in build_prompt("Lamp", "  ")


def test_long_prompt_is_cut_but_still_ends_with_price():
    prompt = build_prompt("t" * 5000, "d" * 5000)
    assert len(prompt) < 900
    assert prompt.endswith("Price: $")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("$1,299.99", 1299.99),
        ("about 45 dollars", 45.0),
        ("a 2-pack for $15", 15.0),
        ("45, maybe 50", 45.0),
        ("0", 0.0),
        ("no idea", None),
        ("", None),
    ],
)
def test_parse_price(text, expected):
    assert parse_price(text) == expected


def test_metrics_with_a_skipped_item():
    metrics = compute_metrics([100, 50, 10, 20], [110, 80, None, 20])
    assert metrics == {
        "n_items": 4,
        "n_skipped": 1,
        "mae": 13.33,  # (10 + 30 + 0) / 3
        "median_abs_error": 10,
        "pct_within_20": 66.7,
    }


def test_metrics_when_everything_is_skipped():
    metrics = compute_metrics([100], [None])
    assert metrics["n_skipped"] == 1
    assert metrics["mae"] is None


def test_clean_description_drops_the_title_line():
    assert clean_description("Title: Lamp  \nBrand: X  \nDetails: LED") == "Brand: X Details: LED"


def test_is_usable():
    text = "A long enough description of a very nice black desk lamp."
    assert is_usable("Desk lamp", text, 20.0)
    assert not is_usable("Desk lamp", text, 0)
    assert not is_usable("Desk lamp", text, None)
    assert not is_usable("Desk lamp", text, 5000)
    assert not is_usable("Desk lamp", "Too short", 20.0)
    assert not is_usable("Desk lamp", text + " Only $20!", 20.0)


def test_the_same_product_is_never_used_twice():
    row = {
        "title": "Desk lamp",
        "summary": "Description: A long enough description of a very nice black desk lamp.",
        "price": 19.99,
    }
    seen = set()
    test_split = select_examples([row, row], 5, seen)
    train_split = select_examples([row], 5, seen)
    assert len(test_split) == 1
    assert train_split == []
    assert test_split[0]["completion"] == "20"  # whole dollars for training
    assert test_split[0]["price"] == 19.99  # exact price for the metrics
