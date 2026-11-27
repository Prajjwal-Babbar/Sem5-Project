import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai


# Load .env from the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


# Get API key
API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")


# Initialise Gemini client
client = genai.Client(api_key=API_KEY)


def call_llm(prompt, model="gemini-3.5-flash-lite", max_retries=3, backoff=2):
    """
    Sends a prompt to Gemini with retry logic and returns the generated response text.
    """
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
            )
            if not response or not response.text:
                raise RuntimeError("Gemini returned an empty response.")
            return response.text
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(backoff * attempt)
    raise RuntimeError(f"Gemini API Error after {max_retries} attempts: {last_err}") from last_err

if __name__ == "__main__":
    response = call_llm(prompt="are you chat gpt?")
    print(response)