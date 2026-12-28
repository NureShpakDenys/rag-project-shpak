import unittest

from src.generation.prompt import REFUSAL_MESSAGE

from src.generation.validator import (
    extract_citations,
    validate_answer,
    generate_with_validation,
    UNCERTAINTY_MESSAGE
)


SOURCES = {
    1: {"chunk_id": "chunk_001"},
    2: {"chunk_id": "chunk_002"},
    3: {"chunk_id": "chunk_003"},
    4: {"chunk_id": "chunk_004"},
    5: {"chunk_id": "chunk_005"}
}


class MockGenerator:
    """Імітація генератора для контрольованих тестів."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = 0

    def generate(self, query, chunks):

        answer = self.answers[self.calls]
        self.calls += 1

        return {
            "answer": answer,
            "sources": SOURCES,
            "model": "mock-model",
            "generation_ms": 10.0,
            "status": "generated"
        }


class TestCitationValidator(unittest.TestCase):

    def test_01_single_citation(self):

        result = validate_answer(
            "LoRA can affect model performance [3].",
            SOURCES
        )

        self.assertTrue(result["valid"])
        self.assertEqual(result["citations"], [3])

        self.assertEqual(
            result["cited_chunk_ids"],
            ["chunk_003"]
        )

    def test_02_multiple_citations(self):

        result = validate_answer(
            "The methods have different risks [1] [3].",
            SOURCES
        )

        self.assertTrue(result["valid"])
        self.assertEqual(result["citations"], [1, 3])

    def test_03_nonexistent_source(self):

        result = validate_answer(
            "Unsupported statement [8].",
            SOURCES
        )

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["invalid_citations"],
            [8]
        )

    def test_04_missing_citations(self):

        result = validate_answer(
            "This answer has no references.",
            SOURCES
        )

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["status"],
            "missing_citations"
        )

    def test_05_invalid_format(self):

        result = validate_answer(
            "Incorrect reference [abc].",
            SOURCES
        )

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["status"],
            "invalid_format"
        )

    def test_06_empty_response(self):

        result = validate_answer("", SOURCES)

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["status"],
            "empty_response"
        )

    def test_07_standard_refusal(self):

        result = validate_answer(
            REFUSAL_MESSAGE,
            SOURCES
        )

        self.assertTrue(result["valid"])

        self.assertEqual(
            result["status"],
            "insufficient_context"
        )

    def test_08_duplicate_citations(self):

        citations = extract_citations(
            "First fact [2]. Second fact [2]."
        )

        self.assertEqual(citations, [2])

    def test_09_mixed_citations(self):

        result = validate_answer(
            "A valid source [1] and invalid source [9].",
            SOURCES
        )

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["invalid_citations"],
            [9]
        )

    def test_10_successful_retry(self):

        generator = MockGenerator([
            "Incorrect source [8].",
            "Corrected answer [2]."
        ])

        result = generate_with_validation(
            generator,
            "Test query",
            []
        )

        self.assertEqual(result["status"], "validated")
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(generator.calls, 2)
        self.assertEqual(result["citations"], [2])

    def test_11_failed_retry(self):

        generator = MockGenerator([
            "Invalid source [9].",
            "Still invalid [10]."
        ])

        result = generate_with_validation(
            generator,
            "Test query",
            []
        )

        self.assertEqual(
            result["status"],
            "validation_failed"
        )

        self.assertEqual(
            result["answer"],
            UNCERTAINTY_MESSAGE
        )

        self.assertEqual(generator.calls, 2)

    def test_12_valid_first_attempt(self):

        generator = MockGenerator([
            "Correct response [1]."
        ])

        result = generate_with_validation(
            generator,
            "Test query",
            []
        )

        self.assertEqual(result["attempts"], 1)
        self.assertEqual(generator.calls, 1)
        self.assertEqual(result["status"], "validated")

    def test_13_zero_reference(self):

        result = validate_answer(
            "Invalid reference [0].",
            SOURCES
        )

        self.assertFalse(result["valid"])

    def test_14_incomplete_reference(self):

        result = validate_answer(
            "Incomplete source [1.",
            SOURCES
        )

        self.assertFalse(result["valid"])


if __name__ == "__main__":
    unittest.main(verbosity=2)