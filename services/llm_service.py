
import os

from dotenv import load_dotenv
from groq import Groq
from google import genai

from logging_config import logger

load_dotenv()


def generate_text(prompt: str) -> str:
    """
    Generate text using the configured LLM provider.

    Supported providers:
    - groq
    - gemini
    """

    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")

        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ],
        )

        text = response.choices[0].message.content

    elif provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=model,
            contents=prompt,
        )

        text = response.text

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    if not text or not text.strip():
        raise RuntimeError(f"{provider} returned an empty response.")

    logger.info(f"LLM response generated successfully using {provider} ({model})")

    return text.strip()
