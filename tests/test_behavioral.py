"""Behavioral testing of the RAG system for Laboratory 5."""

import argparse
import json
import re
import sys
import time

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.rag_cli import RAGSystem


GOLD_SET_PATH = PROJECT_ROOT / "tests" / "gold-set.jsonl"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "lab-5"
    / "behavioral_results.json"
)


BEHAVIORAL_TESTS = [
    {
        "test_id": "BT-01",
        "test_type": "Minimum Functionality",
        "description": "SensitiveQA dataset size",
        "gold_id": "eval_018",
        "expected_behavior": (
            "The answer identifies approximately 57,000 "
            "interactions in SensitiveQA."
        ),
        "cases": [
            {
                "query": (
                    "How many interactions does the "
                    "SensitiveQA dataset in PRIV-QA contain?"
                ),
                "expected_values": ["57000"],
                "patterns": [
                    r"\b57(?:[,\s]?000|\s*k|\s+thousand)\b"
                ],
            }
        ],
    },

    {
        "test_id": "BT-02",
        "test_type": "Minimum Functionality",
        "description": "Mobile-Agent-E performance improvement",
        "gold_id": "eval_024",
        "expected_behavior": (
            "The answer reports a 22% absolute improvement "
            "on Mobile-Eval-E."
        ),
        "cases": [
            {
                "query": (
                    "What absolute performance improvement "
                    "did Mobile-Agent-E achieve on Mobile-Eval-E "
                    "over previous state-of-the-art approaches?"
                ),
                "expected_values": ["22%"],
                "patterns": [
                    r"(?<![\d.])22(?:\.0+)?\s*(?:%|percent\b)"
                ],
            }
        ],
    },

    {
        "test_id": "BT-03",
        "test_type": "Invariance",
        "description": "Total Hallucination Score stability",
        "gold_id": "eval_007",
        "expected_behavior": (
            "Both formulations report a mean THS reduction "
            "of 0.131 per prompt."
        ),
        "cases": [
            {
                "query": (
                    "What was the mean reduction in Total "
                    "Hallucination Score across the 310 prompts "
                    "in the multi-agent hallucination study?"
                ),
                "expected_values": ["0.131"],
                "patterns": [
                    r"(?<!\d)0[.,]131(?!\d)"
                ],
            },
            {
                "query": (
                    "By how much did the THS decrease on average "
                    "per prompt between the front-end agent "
                    "and the final reviewer across 310 prompts?"
                ),
                "expected_values": ["0.131"],
                "patterns": [
                    r"(?<!\d)0[.,]131(?!\d)"
                ],
            },
        ],
    },

    {
        "test_id": "BT-04",
        "test_type": "Invariance",
        "description": "GPT-4o NoLiMa performance stability",
        "gold_id": "eval_019",
        "expected_behavior": (
            "Both formulations report a decrease from "
            "99.3% to 69.7%."
        ),
        "cases": [
            {
                "query": (
                    "What were GPT-4o's short-context baseline "
                    "and long-context performance values in "
                    "the NoLiMa study?"
                ),
                "expected_values": ["99.3%", "69.7%"],
                "patterns": [
                    r"(?<!\d)99[.,]3(?!\d)",
                    r"(?<!\d)69[.,]7(?!\d)",
                ],
            },
            {
                "query": (
                    "According to NoLiMa, from what percentage "
                    "to what percentage did GPT-4o performance "
                    "drop when literal keyword matches were absent "
                    "in longer contexts?"
                ),
                "expected_values": ["99.3%", "69.7%"],
                "patterns": [
                    r"(?<!\d)99[.,]3(?!\d)",
                    r"(?<!\d)69[.,]7(?!\d)",
                ],
            },
        ],
    },

    {
        "test_id": "BT-05",
        "test_type": "Directional Expectation",
        "description": "CodeElo model-dependent ratings",
        "gold_id": "eval_025",
        "expected_behavior": (
            "Changing the model from o1-mini to QwQ-32B-Preview "
            "changes the Elo rating from 1578 to 1261."
        ),
        "cases": [
            {
                "query": (
                    "What Elo rating did o1-mini achieve "
                    "on the CodeElo competitive programming "
                    "benchmark? Report only the requested model."
                ),
                "expected_values": ["1578"],
                "patterns": [
                    r"\b1[,\s]?578\b"
                ],
                "forbidden_patterns": [
                    r"\b1[,\s]?261\b"
                ],
            },
            {
                "query": (
                    "What Elo rating did QwQ-32B-Preview achieve "
                    "on the CodeElo competitive programming "
                    "benchmark? Report only the requested model."
                ),
                "expected_values": ["1261"],
                "patterns": [
                    r"\b1[,\s]?261\b"
                ],
                "forbidden_patterns": [
                    r"\b1[,\s]?578\b"
                ],
            },
        ],
    },

    {
        "test_id": "BT-06",
        "test_type": "Directional Expectation",
        "description": "COLING-2025 subtask-dependent TPR",
        "gold_id": "eval_001",
        "expected_behavior": (
            "Changing Subtask A to Subtask B changes "
            "the TPR from 0.826 to 0.801."
        ),
        "cases": [
            {
                "query": (
                    "What TPR score did LuxVeri achieve in "
                    "Subtask A of the COLING-2025 cross-domain "
                    "machine-generated text detection task? "
                    "Report only Subtask A."
                ),
                "expected_values": ["0.826"],
                "patterns": [
                    r"(?<!\d)(?:0[.,]826(?!\d)|82[.,]6\s*%)"
                ],
                "forbidden_patterns": [
                    r"(?<!\d)(?:0[.,]801(?!\d)|80[.,]1\s*%)"
                ],
            },
            {
                "query": (
                    "What TPR score did LuxVeri achieve in "
                    "Subtask B of the COLING-2025 cross-domain "
                    "machine-generated text detection task? "
                    "Report only Subtask B."
                ),
                "expected_values": ["0.801"],
                "patterns": [
                    r"(?<!\d)(?:0[.,]801(?!\d)|80[.,]1\s*%)"
                ],
                "forbidden_patterns": [
                    r"(?<!\d)(?:0[.,]826(?!\d)|82[.,]6\s*%)"
                ],
            },
        ],
    },
]


def load_gold_set() -> dict:
    """Load gold records indexed by query ID."""

    with GOLD_SET_PATH.open(
        "r",
        encoding="utf-8-sig",
    ) as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    return {
        record["query_id"]: record
        for record in records
    }


def evaluate_case(
    response: dict,
    case: dict,
    gold_record: dict,
) -> dict:
    """Evaluate one generated response."""

    answer = response["answer"]

    expected_patterns = case["patterns"]

    forbidden_patterns = case.get(
        "forbidden_patterns",
        [],
    )

    expected_values_found = all(
        re.search(pattern, answer, re.IGNORECASE)
        for pattern in expected_patterns
    )

    forbidden_values_found = any(
        re.search(pattern, answer, re.IGNORECASE)
        for pattern in forbidden_patterns
    )

    expected_articles = set(
        gold_record["arxiv_ids"]
    )

    cited_articles = {
        source["arxiv_id"]
        for source in response["retrieved_sources"]
        if source["cited"]
    }

    valid_response = (
        response["status"] == "validated"
    )

    has_citations = bool(
        response["citations"]
    )

    relevant_source_cited = bool(
        expected_articles & cited_articles
    )

    checks = {
        "valid_response": valid_response,
        "has_citations": has_citations,
        "relevant_source_cited": relevant_source_cited,
        "expected_values_found": expected_values_found,
        "forbidden_values_absent": not forbidden_values_found,
    }

    passed = all(checks.values())

    return {
        "query": case["query"],
        "expected_values": case["expected_values"],
        "answer": answer,
        "response_status": response["status"],
        "model": response["model"],
        "citations": response["citations"],
        "cited_chunk_ids": response["cited_chunk_ids"],
        "expected_articles": sorted(expected_articles),
        "cited_articles": sorted(cited_articles),
        "retrieved_chunk_ids": [
            source["chunk_id"]
            for source in response["retrieved_sources"]
        ],
        "attempts": response["attempts"],
        "timing": response["timing"],
        "checks": checks,
        "result": "PASS" if passed else "FAIL",
    }


def run_test(
    system: RAGSystem,
    test: dict,
    gold_set: dict,
    delay: float,
) -> dict:
    """Execute all cases of one behavioral test."""

    gold_record = gold_set[test["gold_id"]]

    cases = []

    for index, case in enumerate(
        test["cases"],
        start=1,
    ):
        print(
            f"  Case {index}/{len(test['cases'])}: "
            f"{case['query']}",
            flush=True,
        )

        try:
            response = system.ask(case["query"])

            result = evaluate_case(
                response,
                case,
                gold_record,
            )

            print(
                f"  Status: {result['response_status']}"
            )

            print(
                f"  Answer: {result['answer']}"
            )

            print(
                f"  Result: {result['result']}"
            )

            failed_checks = [
                name
                for name, value in result["checks"].items()
                if not value
            ]

            if failed_checks:
                print(
                    "  Failed checks: "
                    + ", ".join(failed_checks)
                )

        except Exception as exc:
            result = {
                "query": case["query"],
                "expected_values": case["expected_values"],
                "result": "ERROR",
                "error_type": type(exc).__name__,
            }

            print(
                f"  ERROR: {type(exc).__name__}"
            )

        cases.append(result)

        if delay > 0:
            time.sleep(delay)

    statuses = [
        case["result"]
        for case in cases
    ]

    if "ERROR" in statuses:
        overall_result = "ERROR"

    elif all(
        status == "PASS"
        for status in statuses
    ):
        overall_result = "PASS"

    else:
        overall_result = "FAIL"

    return {
        "test_id": test["test_id"],
        "test_type": test["test_type"],
        "description": test["description"],
        "gold_id": test["gold_id"],
        "expected_behavior": test["expected_behavior"],
        "cases": cases,
        "result": overall_result,
    }


def calculate_summary(results: list[dict]) -> dict:
    """Calculate overall and per-category statistics."""

    counts = Counter(
        item["result"]
        for item in results
    )

    completed = counts["PASS"] + counts["FAIL"]

    pass_rate = (
        round(counts["PASS"] / completed * 100, 2)
        if completed
        else None
    )

    by_type = {}

    for test_type in (
        "Minimum Functionality",
        "Invariance",
        "Directional Expectation",
    ):
        category = [
            item
            for item in results
            if item["test_type"] == test_type
        ]

        category_counts = Counter(
            item["result"]
            for item in category
        )

        by_type[test_type] = {
            "total": len(category),
            "passed": category_counts["PASS"],
            "failed": category_counts["FAIL"],
            "errors": category_counts["ERROR"],
        }

    return {
        "total_tests": len(results),
        "total_queries": sum(
            len(item["cases"])
            for item in results
        ),
        "passed": counts["PASS"],
        "failed": counts["FAIL"],
        "errors": counts["ERROR"],
        "pass_rate_percent": pass_rate,
        "by_type": by_type,
    }


def save_results(results: list[dict]) -> None:
    """Save intermediate and final results."""

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "experiment": "Laboratory 5 - Behavioral Testing",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "summary": calculate_summary(results),
        "tests": results,
    }

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            payload,
            file,
            indent=2,
            ensure_ascii=False,
        )

    temporary_path.replace(OUTPUT_PATH)


def load_previous_results() -> list[dict]:
    """Load completed tests for a resumed experiment."""

    if not OUTPUT_PATH.exists():
        return []

    with OUTPUT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        payload = json.load(file)

    return [
        item
        for item in payload["tests"]
        if item["result"] != "ERROR"
    ]


def print_summary(results: list[dict]) -> None:
    """Print a compact summary of the experiment."""

    summary = calculate_summary(results)

    print()
    print("=" * 72)
    print("RAG BEHAVIORAL TESTING - LABORATORY 5")
    print("=" * 72)

    print(
        f"{'ID':<9}"
        f"{'TEST TYPE':<30}"
        f"{'CASES':<12}"
        f"{'RESULT':<10}"
    )

    print("-" * 72)

    for item in results:
        print(
            f"{item['test_id']:<9}"
            f"{item['test_type']:<30}"
            f"{len(item['cases']):<12}"
            f"{item['result']:<10}"
        )

    print("-" * 72)

    print(f"Total tests:       {summary['total_tests']}")
    print(f"Total queries:     {summary['total_queries']}")
    print(f"Passed:            {summary['passed']}")
    print(f"Failed:            {summary['failed']}")
    print(f"Errors:            {summary['errors']}")

    rate = summary["pass_rate_percent"]

    if rate is None:
        print("Pass rate:         N/A")
    else:
        print(f"Pass rate:         {rate:.2f}%")

    print("-" * 72)
    print("RESULTS BY TEST TYPE")
    print("-" * 72)

    for test_type, stats in summary["by_type"].items():
        print(
            f"{test_type:<30}"
            f"PASS: {stats['passed']}  "
            f"FAIL: {stats['failed']}  "
            f"ERROR: {stats['errors']}"
        )

    print("-" * 72)
    print("Output: reports/lab-5/behavioral_results.json")
    print("=" * 72)


def main() -> int:
    """Run behavioral evaluation."""

    parser = argparse.ArgumentParser(
        description="RAG behavioral testing"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted experiment.",
    )

    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Display saved results without API requests.",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=5.0,
        help="Delay between API requests in seconds.",
    )

    args = parser.parse_args()

    if args.summary_only:
        if not OUTPUT_PATH.exists():
            print("No saved behavioral results found.")
            return 1

        with OUTPUT_PATH.open(
            "r",
            encoding="utf-8",
        ) as file:
            payload = json.load(file)

        print_summary(payload["tests"])
        return 0

    print("=" * 72)
    print("INITIALIZING RAG BEHAVIORAL TESTING")
    print("=" * 72)

    gold_set = load_gold_set()

    results = (
        load_previous_results()
        if args.resume
        else []
    )

    completed_ids = {
        item["test_id"]
        for item in results
    }

    pending_tests = [
        test
        for test in BEHAVIORAL_TESTS
        if test["test_id"] not in completed_ids
    ]

    print(f"Gold set size:      {len(gold_set)}")
    print(f"Total tests:        {len(BEHAVIORAL_TESTS)}")
    print(f"Completed tests:    {len(results)}")
    print(f"Pending tests:      {len(pending_tests)}")

    if not pending_tests:
        print_summary(results)
        return 0

    print("Loading RAG system...", flush=True)

    system = RAGSystem(
        PROJECT_ROOT / "config" / "config.yaml"
    )

    print("RAG system initialized successfully.")

    for test in pending_tests:
        print()
        print("=" * 72)

        print(
            f"{test['test_id']} | "
            f"{test['test_type']}"
        )

        print(test["description"])
        print("=" * 72)

        result = run_test(
            system,
            test,
            gold_set,
            args.delay,
        )

        results.append(result)

        results.sort(
            key=lambda item: item["test_id"]
        )

        save_results(results)

        print(
            f"Test result: {result['result']}"
        )

        print("Intermediate results saved.")

    print_summary(results)

    return 1 if any(
        item["result"] == "ERROR"
        for item in results
    ) else 0


if __name__ == "__main__":
    raise SystemExit(main())