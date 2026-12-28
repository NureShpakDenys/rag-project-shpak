import time
from pathlib import Path

import yaml

from dotenv import dotenv_values
from google import genai
from google.genai import types, errors

from src.generation.prompt import (
    SYSTEM_INSTRUCTION,
    build_prompt,
    REFUSAL_MESSAGE
)


class GeminiGenerator:
    """Генерація відповідей на основі знайденого контексту."""

    def __init__(
        self,
        config_path: Path = Path("config/config.yaml")
    ) -> None:

        with open(config_path, encoding="utf-8") as file:
            config = yaml.safe_load(file)

        generation = config["generation"]

        self.model_name = generation["model_name"]
        self.top_k = generation["top_k_chunks"]

        env_name = generation["api_key_env"]

        api_key = dotenv_values(".env").get(env_name)

        if not api_key or not api_key.strip():
            raise ValueError(
                f"Missing API key: {env_name}"
            )

        self.client = genai.Client(
            api_key=api_key.strip()
        )

    def generate(
        self,
        query: str,
        chunks: list[dict]
    ) -> dict:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if len(chunks) < 3:
            return {
                "answer": REFUSAL_MESSAGE,
                "sources": {},
                "generation_ms": 0.0,
                "model": self.model_name,
                "status": "insufficient_context"
            }

        prompt, sources = build_prompt(
            query=query,
            chunks=chunks,
            top_k=self.top_k
        )

        start = time.perf_counter()

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION
                )
            )

        except errors.APIError as exc:
            raise RuntimeError(
                f"Gemini API error. Code: {exc.code}"
            ) from None

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        answer = (response.text or "").strip()

        if not answer:
            status = "empty_response"

        elif answer == REFUSAL_MESSAGE:
            status = "insufficient_context"

        else:
            status = "generated"

        return {
            "answer": answer,
            "sources": sources,
            "generation_ms": round(elapsed, 2),
            "model": self.model_name,
            "status": status
        }