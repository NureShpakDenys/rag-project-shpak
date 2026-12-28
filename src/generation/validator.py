import re
from typing import Any

from src.generation.prompt import REFUSAL_MESSAGE


UNCERTAINTY_MESSAGE = (
    "Unable to provide a reliable answer "
    "with verified source citations."
)


def extract_citations(answer: str) -> list[int]:
    """Виокремлення номерів цитованих джерел."""

    matches = re.findall(r"\[([0-9]+)\]", answer)

    return sorted({
        int(number)
        for number in matches
    })


def validate_answer(
    answer: str,
    sources: dict[int, dict]
) -> dict[str, Any]:
    """Перевірка коректності відповіді мовної моделі."""

    answer = (answer or "").strip()

    result = {
        "valid": False,
        "status": "",
        "citations": [],
        "cited_chunk_ids": [],
        "invalid_citations": []
    }

    if not answer:
        result["status"] = "empty_response"
        return result

    if answer == REFUSAL_MESSAGE:
        result["valid"] = True
        result["status"] = "insufficient_context"
        return result

    remaining_text = re.sub(
        r"\[[0-9]+\]",
        "",
        answer
    )

    if "[" in remaining_text or "]" in remaining_text:
        result["status"] = "invalid_format"
        return result

    citations = extract_citations(answer)

    result["citations"] = citations

    if not citations:
        result["status"] = "missing_citations"
        return result

    if not re.search(r"\w", remaining_text):
        result["status"] = "empty_content"
        return result

    invalid = [
        number
        for number in citations
        if number not in sources
    ]

    if invalid:
        result["status"] = "invalid_citations"
        result["invalid_citations"] = invalid
        return result

    result["cited_chunk_ids"] = [
        sources[number]["chunk_id"]
        for number in citations
    ]

    result["valid"] = True
    result["status"] = "validated"

    return result


def generate_with_validation(
    generator,
    query: str,
    chunks: list[dict]
) -> dict[str, Any]:
    """Генерація з перевіркою та однією повторною спробою."""

    total_generation_ms = 0.0
    validation_history = []

    for attempt in range(1, 3):

        response = generator.generate(
            query=query,
            chunks=chunks
        )

        total_generation_ms += response["generation_ms"]

        validation = validate_answer(
            response["answer"],
            response["sources"]
        )

        validation_history.append(
            {
                "attempt": attempt,
                "status": validation["status"],
                "invalid_citations": (
                    validation["invalid_citations"]
                )
            }
        )

        if validation["valid"]:

            return {
                "answer": response["answer"],
                "model": response["model"],
                "sources": response["sources"],
                "status": validation["status"],
                "citations": validation["citations"],
                "cited_chunk_ids": (
                    validation["cited_chunk_ids"]
                ),
                "attempts": attempt,
                "generation_ms": round(
                    total_generation_ms, 2
                ),
                "validation_history": validation_history
            }

    return {
        "answer": UNCERTAINTY_MESSAGE,
        "model": response["model"],
        "sources": response["sources"],
        "status": "validation_failed",
        "citations": [],
        "cited_chunk_ids": [],
        "attempts": 2,
        "generation_ms": round(
            total_generation_ms, 2
        ),
        "validation_history": validation_history
    }