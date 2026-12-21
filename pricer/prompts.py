"""The ONE prompt format used for training, testing and the Groq baseline.

If training and testing used different wording, the fine-tuned model would be
judged on a format it never saw. Keeping it in one function prevents that.
"""

# Very long texts are cut so that every prompt fits in MAX_LENGTH tokens
# (config.py). The price comes last, so an over-long prompt would lose it.
MAX_TITLE_CHARS = 200
MAX_DESCRIPTION_CHARS = 600


def build_prompt(title: str, description: str) -> str:
    """Return the prompt for one product. The model continues after 'Price: $'."""
    title = title.strip()[:MAX_TITLE_CHARS]
    description = description.strip()[:MAX_DESCRIPTION_CHARS] or "No description provided"
    return (
        "Estimate the price of this item in US dollars.\n"
        f"Title: {title}\n"
        f"Description: {description}\n\n"
        "Price: $"
    )
