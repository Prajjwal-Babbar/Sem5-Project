"""Gemini LLM client wrapper with environment loading and retry handling."""

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)


def call_llm(
    prompt: str,
    model: str = "gemini-3.5-flash-lite",
    max_retries: int = 3,
    backoff: int = 2,
) -> str:
    """Send a prompt to Gemini with exponential backoff and return the response text."""
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            if not response or not response.text:
                raise RuntimeError("Gemini returned an empty response.")
            return response.text
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(backoff * attempt)
    raise RuntimeError(f"Gemini API Error after {max_retries} attempts: {last_error}") from last_error


if __name__ == "__main__":
    print(call_llm("Reply with 'ok' if the Gemini client is working."))
