import time

from groq import RateLimitError

MAX_RETRIES = 2
DEFAULT_WAIT_SECONDS = 10
MAX_WAIT_SECONDS = 60

SYSTEM_PROMPT = "You estimate product prices. Reply with only one number: the price in US dollars."


def ask_groq(client, model: str, prompt: str) -> str | None:
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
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
    try:
        return float(error.response.headers["retry-after"])
    except (KeyError, ValueError):
        return DEFAULT_WAIT_SECONDS
