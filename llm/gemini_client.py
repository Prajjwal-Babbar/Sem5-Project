import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


# Load .env from the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


# Get API key
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")


# Initialise Gemini client
client = genai.Client(api_key=API_KEY)


def call_llm(prompt, model="gemini-3.5-flash-lite"):

    """
    Sends a prompt to Gemini and returns the generated response.
    """

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt
        )

        return response.text

    except Exception as e:
        print("Gemini API Error:", e)
        return None

if __name__ == "__main__":
    response = call_llm(prompt="are you chat gpt?")
    print(response)