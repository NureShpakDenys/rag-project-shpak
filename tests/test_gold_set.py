"""Automated validation of the gold evaluation dataset."""

import json
import unittest
from collections import Counter
from pathlib import Path

from src.generation.prompt import REFUSAL_MESSAGE


ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    """Load JSONL records from the specified file."""

    with (ROOT / path).open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file]


class TestGoldSet(unittest.TestCase):
    """Validate the structure and consistency of the gold dataset."""

    @classmethod
    def setUpClass(cls):
        """Load evaluation records and corpus references once."""

        cls.rows = read_jsonl("tests/gold-set.jsonl")
        cls.original = read_jsonl("tests/eval-set.jsonl")

        cls.chunks = {
            c["chunk_id"]: c["arxiv_id"]
            for c in read_jsonl("data/chunks.jsonl")
        }

    def test_distribution(self):
        """Check the number of queries in each category."""

        counts = Counter(
            r["difficulty"]
            for r in self.rows
        )

        self.assertEqual(
            counts,
            {
                "standard": 25,
                "complex": 6,
                "negative": 4,
            },
        )

    def test_fields(self):
        """Check required fields and their data types."""

        for r in self.rows:
            with self.subTest(query=r.get("query_id")):

                for key in (
                    "query_id",
                    "query",
                    "expected_answer",
                    "query_type",
                    "difficulty",
                ):
                    self.assertIsInstance(r[key], str)
                    self.assertTrue(r[key].strip())

                self.assertIsInstance(
                    r["expected_refusal"],
                    bool,
                )

                for key in (
                    "relevant_chunk_ids",
                    "arxiv_ids",
                ):
                    self.assertIsInstance(r[key], list)

                    for value in r[key]:
                        self.assertIsInstance(value, str)
                        self.assertTrue(value.strip())

    def test_unique_queries(self):
        """Check that query IDs and query texts are unique."""

        for key in ("query_id", "query"):

            values = {
                " ".join(r[key].casefold().split())
                for r in self.rows
            }

            self.assertEqual(
                len(values),
                len(self.rows),
                key,
            )

    def test_original_queries(self):
        """Verify preservation of the original evaluation queries."""

        standard = {
            r["query_id"]: r
            for r in self.rows
            if r["difficulty"] == "standard"
        }

        self.assertEqual(
            set(standard),
            {
                r["query_id"]
                for r in self.original
            },
        )

        for old in self.original:
            r = standard[old["query_id"]]

            for key in ("query", "query_type"):
                self.assertEqual(
                    r[key],
                    old[key],
                )

            self.assertEqual(
                r["relevant_chunk_ids"],
                [old["relevant_chunk_id"]],
            )

            self.assertEqual(
                r["arxiv_ids"],
                [old["arxiv_id"]],
            )

    def test_chunk_references(self):
        """Check chunk existence and corresponding article IDs."""

        for r in self.rows:
            with self.subTest(query=r["query_id"]):

                ids = r["relevant_chunk_ids"]

                self.assertEqual(
                    len(ids),
                    len(set(ids)),
                )

                self.assertEqual(
                    [
                        self.chunks[c]
                        for c in ids
                    ],
                    r["arxiv_ids"],
                )

    def test_complex_queries(self):
        """Check that complex queries use multiple articles."""

        for r in self.rows:

            if r["difficulty"] == "complex":

                self.assertEqual(
                    r["query_type"],
                    "multi_source_synthesis",
                )

                self.assertGreaterEqual(
                    len(set(r["arxiv_ids"])),
                    2,
                    r["query_id"],
                )

    def test_refusals(self):
        """Check the expected behavior of negative queries."""

        for r in self.rows:
            with self.subTest(query=r["query_id"]):

                negative = r["difficulty"] == "negative"

                self.assertEqual(
                    r["expected_refusal"],
                    negative,
                )

                self.assertEqual(
                    r["expected_answer"] == REFUSAL_MESSAGE,
                    negative,
                )

                self.assertEqual(
                    r["query_type"] == "out_of_domain",
                    negative,
                )

                if negative:
                    self.assertEqual(
                        r["relevant_chunk_ids"],
                        [],
                    )

                    self.assertEqual(
                        r["arxiv_ids"],
                        [],
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)