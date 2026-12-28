import json
import statistics
import time
from pathlib import Path

from src.rag_cli import RAGSystem
from src.generation.prompt import REFUSAL_MESSAGE


EVAL_PATH = Path("tests/eval-set.jsonl")

OUTPUT_DIR = Path("reports/lab-4")

RESULTS_PATH = OUTPUT_DIR / "generation_results.json"

SELECTED_IDS = [
    "eval_001",
    "eval_005",
    "eval_007",
    "eval_011",
    "eval_017",
]


def build_queries():

    with open(EVAL_PATH, encoding="utf-8") as file:

        dataset = {
            item["query_id"]: item
            for line in file
            if line.strip()
            for item in [json.loads(line)]
        }

    queries = []

    for query_id in SELECTED_IDS:

        item = dataset[query_id]

        queries.append({
            "query_id": query_id,
            "query": item["query"],
            "query_type": item["query_type"],
            "relevant_chunk_id": item["relevant_chunk_id"],
            "expected_behavior": "answer"
        })

    queries.append({
        "query_id": "custom_006",
        "query": (
            "Compare different approaches to reducing "
            "hallucinations in large language models. "
            "What are their main mechanisms and differences?"
        ),
        "query_type": "comparative",
        "relevant_chunk_id": None,
        "expected_behavior": "answer"
    })

    queries.append({
        "query_id": "custom_007",
        "query": (
            "How can I prepare traditional "
            "Italian lasagna at home?"
        ),
        "query_type": "out_of_domain",
        "relevant_chunk_id": None,
        "expected_behavior": "refusal"
    })

    return queries


def analyze_result(query, result):

    retrieved_ids = {
        source["chunk_id"]
        for source in result["retrieved_sources"]
    }

    cited_ids = set(result["cited_chunk_ids"])

    expected_id = query["relevant_chunk_id"]

    target_retrieved = (
        expected_id in retrieved_ids
        if expected_id else None
    )

    target_cited = (
        expected_id in cited_ids
        if expected_id else None
    )

    citation_mapping = {
        source["number"]: source["chunk_id"]
        for source in result["retrieved_sources"]
    }

    citations_valid = (
        bool(result["citations"])
        and all(
            number in citation_mapping
            for number in result["citations"]
        )
        and {
            citation_mapping[number]
            for number in result["citations"]
        } == cited_ids
    )

    if query["expected_behavior"] == "refusal":

        behavior_passed = (
            result["status"] == "insufficient_context"
            and result["answer"] == REFUSAL_MESSAGE
            and not result["citations"]
            and not cited_ids
        )

    else:

        behavior_passed = (
            result["status"] == "validated"
            and citations_valid
        )

    cited_articles = {
        source["arxiv_id"]
        for source in result["retrieved_sources"]
        if source["chunk_id"] in cited_ids
    }

    return {
        "target_retrieved": target_retrieved,
        "target_cited": target_cited,
        "citation_count": len(cited_ids),
        "cited_article_count": len(cited_articles),
        "citations_valid": (
            citations_valid
            if result["citations"] else None
        ),
        "behavior_passed": behavior_passed,
        "word_count": len(result["answer"].split()),
        "within_word_limit": (
            len(result["answer"].split()) <= 150
        )
    }


def calculate_summary(records):

    successful = [
        item for item in records
        if "result" in item
    ]

    if not successful:
        return {
            "total_queries": len(records),
            "completed": 0,
            "errors": len(records)
        }

    references = [
        item for item in successful
        if item["relevant_chunk_id"] is not None
    ]

    timings = [
        item["result"]["timing"]
        for item in successful
    ]

    validated = [
        item for item in successful
        if item["result"]["status"] == "validated"
    ]

    return {
        "total_queries": len(records),

        "completed": len(successful),

        "errors": len(records) - len(successful),

        "validated_answers": len(validated),

        "refusals": sum(
            item["result"]["status"] == "insufficient_context"
            for item in successful
        ),

        "validation_failures": sum(
            item["result"]["status"] == "validation_failed"
            for item in successful
        ),

        "expected_behavior_passed": sum(
            item["analysis"]["behavior_passed"]
            for item in successful
        ),

        "reference_queries": len(references),

        "targets_retrieved": sum(
            item["analysis"]["target_retrieved"]
            for item in references
        ),

        "targets_cited": sum(
            item["analysis"]["target_cited"]
            for item in references
        ),

        "repeated_generation": sum(
            item["result"]["attempts"] > 1
            for item in successful
        ),

        "mean_retrieval_ms": round(
            statistics.mean(
                item["retrieval_ms"] for item in timings
            ), 2
        ),

        "mean_generation_ms": round(
            statistics.mean(
                item["generation_ms"] for item in timings
            ), 2
        ),

        "median_generation_ms": round(
            statistics.median(
                item["generation_ms"] for item in timings
            ), 2
        ),

        "mean_total_ms": round(
            statistics.mean(
                item["total_ms"] for item in timings
            ), 2
        ),

        "median_total_ms": round(
            statistics.median(
                item["total_ms"] for item in timings
            ), 2
        )
    }


def save_results(records):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "summary": calculate_summary(records),
        "results": records
    }

    temporary_path = RESULTS_PATH.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2
        )

    temporary_path.replace(RESULTS_PATH)


def main():

    queries = build_queries()

    print("=" * 78)
    print("END-TO-END RAG EVALUATION")
    print("=" * 78)
    print(f"Queries: {len(queries)}")

    print("\nInitializing RAG system...")

    system = RAGSystem()

    system.searcher.search(
        query="Natural language processing",
        top_k=5
    )

    records = []

    if RESULTS_PATH.exists():

        with open(RESULTS_PATH, encoding="utf-8") as file:
            previous = json.load(file)

        records = [
            item
            for item in previous["results"]
            if "result" in item
            and any(
                query["query_id"] == item["query_id"]
                and query["query"] == item["query"]
                for query in queries
            )
        ]

    completed_ids = {
        item["query_id"]
        for item in records
    }

    for index, query in enumerate(queries, start=1):

        if query["query_id"] in completed_ids:
            print(f"Already completed: {query['query_id']}")
            continue

        print("\n" + "=" * 78)
        print(
            f"[{index}/{len(queries)}] "
            f"{query['query_id']}"
        )
        print(query["query"])

        try:

            result = system.ask(query["query"])

            analysis = analyze_result(query, result)

            record = {
                **query,
                "result": result,
                "analysis": analysis
            }

            print(f"Status: {result['status']}")
            print(f"Attempts: {result['attempts']}")
            print(f"Citations: {result['citations']}")
            print(
                "Target retrieved:",
                analysis["target_retrieved"]
            )
            print(
                "Target cited:",
                analysis["target_cited"]
            )
            print(
                "Expected behavior:",
                analysis["behavior_passed"]
            )
            print(
                "Total time:",
                result["timing"]["total_ms"],
                "ms"
            )

            print("-" * 78)
            print(result["answer"])

        except Exception as exc:

            record = {
                **query,
                "error_type": type(exc).__name__,
                "error": (
                    str(exc)
                    if isinstance(exc, RuntimeError)
                    and str(exc).startswith("Gemini API error")
                    else "Execution failed"
                )
            }

            print("ERROR:", record["error_type"])
            print(record["error"])

        records.append(record)

        save_results(records)

        if index < len(queries):
            time.sleep(5)

    records.sort(
        key=lambda item: next(
            i for i, query in enumerate(queries)
            if query["query_id"] == item["query_id"]
        )
    )

    save_results(records)

    summary = calculate_summary(records)

    print("\n" + "=" * 78)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 78)

    for name, value in summary.items():
        print(f"{name}: {value}")

    print("=" * 78)
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()