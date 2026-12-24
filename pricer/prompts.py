MAX_TITLE_CHARS = 200
MAX_DESCRIPTION_CHARS = 600


def build_prompt(title: str, description: str) -> str:
    title = title.strip()[:MAX_TITLE_CHARS]
    description = description.strip()[:MAX_DESCRIPTION_CHARS] or "No description provided"
    return (
        "Estimate the price of this item in US dollars.\n"
        f"Title: {title}\n"
        f"Description: {description}\n\n"
        "Price: $"
    )
