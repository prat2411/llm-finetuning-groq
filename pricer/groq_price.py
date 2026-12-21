"""Ask a Groq-hosted model for a price. Used by the baseline script and the demo."""

import time

from groq import RateLimitError

MAX_RETRIES = 2
DEFAULT_WAIT_SECONDS = 10
MAX_WAIT_SECONDS = 60  # a longer wait means the DAILY limit is used up

SYSTEM_PROMPT = "You estimate product prices. Reply with only one number: the price in US dollars."


def ask_groq(client, model: str, prompt: str) -> str | None:
    """Return the model's text answer, or None if we are still rate limited.

    Create the client with Groq(max_retries=0): the library has its own hidden
    retries, and we want only the retries that are written here.
    """
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,  # same idea as greedy decoding: repeatable answers
                # gpt-oss "thinks" before it answers and those tokens count too.
                # Low effort saves quota; 1024 leaves room for the final number.
                reasoning_effort="low",
                max_completion_tokens=1024,
            )
            return response.choices[0].message.content or ""
        except RateLimitError as error:
            wait = seconds_to_wait(error)
            if attempt == MAX_RETRIES or wait > MAX_WAIT_SECONDS:
                return None
            time.sleep(wait)


def seconds_to_wait(error: RateLimitError) -> float:
    """Use the server's retry-after header when it is there."""
    try:
        return float(error.response.headers["retry-after"])
    except (KeyError, ValueError):
        return DEFAULT_WAIT_SECONDS
