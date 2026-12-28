import argparse
import json
import sys
import time
from pathlib import Path

from src.generation.validator import generate_with_validation


class RAGSystem:
    """Інтегрована система пошуку та генерації відповідей."""

    def __init__(
        self,
        config_path: Path = Path("config/config.yaml")
    ) -> None:

        from src.retrieval.hybrid_search import HybridSearcher
        from src.generation.generator import GeminiGenerator

        self.searcher = HybridSearcher(config_path)
        self.generator = GeminiGenerator(config_path)
    def ask(self, query: str) -> dict:
        """Виконання повного циклу RAG."""

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        start = time.perf_counter()

        # Гібридний пошук
        chunks, retrieval_ms = self.searcher.search(
            query=query,
            top_k=self.generator.top_k
        )

        # Генерація та перевірка відповіді
        response = generate_with_validation(
            generator=self.generator,
            query=query,
            chunks=chunks
        )

        # Формування переліку знайдених джерел
        retrieved_sources = []

        for number, chunk in enumerate(chunks, start=1):

            retrieved_sources.append({
                "number": number,
                "chunk_id": chunk["chunk_id"],
                "arxiv_id": chunk["arxiv_id"],
                "title": chunk["title"],
                "published": chunk["published"],
                "dense_rank": chunk["dense_rank"],
                "bm25_rank": chunk["bm25_rank"],
                "rrf_score": chunk["rrf_score"],
                "cited": number in response["citations"],
                "url": (
                    "https://arxiv.org/abs/"
                    + chunk["arxiv_id"]
                )
            })

        total_ms = (
            time.perf_counter() - start
        ) * 1000

        return {
            "query": query,
            "model": response["model"],
            "retrieval_method": "Hybrid RRF",
            "status": response["status"],
            "answer": response["answer"],
            "citations": response["citations"],
            "cited_chunk_ids": response["cited_chunk_ids"],
            "retrieved_sources": retrieved_sources,
            "attempts": response["attempts"],
            "validation_history": (
                response["validation_history"]
            ),
            "timing": {
                "retrieval_ms": retrieval_ms,
                "generation_ms": response["generation_ms"],
                "total_ms": round(total_ms, 2)
            }
        }


def print_result(result: dict) -> None:
    """Виведення структурованої відповіді у консоль."""

    print("=" * 78)
    print("ARXIV-CL RESEARCH ASSISTANT")
    print("=" * 78)

    print(f"Query: {result['query']}")
    print(f"Model: {result['model']}")
    print(f"Retrieval: {result['retrieval_method']}")
    print(f"Status: {result['status']}")
    print(f"Generation attempts: {result['attempts']}")

    print("-" * 78)
    print("ANSWER")
    print("-" * 78)

    print(result["answer"])

    print("-" * 78)
    print("CITED SOURCES")
    print("-" * 78)

    cited_sources = [
        source
        for source in result["retrieved_sources"]
        if source["cited"]
    ]

    if not cited_sources:
        print("No cited sources.")

    for source in cited_sources:

        print(
            f"[{source['number']}] "
            f"{source['title']}"
        )

        print(f"    ID: {source['chunk_id']}")
        print(f"    URL: {source['url']}")

    print("-" * 78)
    print("RETRIEVAL RESULTS")
    print("-" * 78)

    for source in result["retrieved_sources"]:

        print(
            f"[{source['number']}] "
            f"{source['chunk_id']} | "
            f"RRF={source['rrf_score']:.8f} | "
            f"Dense={source['dense_rank']} | "
            f"BM25={source['bm25_rank']}"
        )

    print("-" * 78)
    print("PERFORMANCE")
    print("-" * 78)

    timing = result["timing"]

    print(f"Retrieval time: {timing['retrieval_ms']} ms")
    print(f"Generation time: {timing['generation_ms']} ms")
    print(f"Total time: {timing['total_ms']} ms")

    print("=" * 78)


def save_result(result: dict, output_path: Path) -> None:
    """Збереження результатів у форматі JSON."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2
        )


def main() -> int:

    parser = argparse.ArgumentParser(
        description="ArXiv-CL Research Assistant"
    )

    parser.add_argument(
        "--query",
        "-q",
        required=True,
        help="Research question in English"
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output"
    )

    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Save the result to a JSON file"
    )

    args = parser.parse_args()

    try:

        if not args.query.strip():
            raise ValueError("Query cannot be empty.")

        system = RAGSystem()

        result = system.ask(args.query)

        if args.json:

            print(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2
                )
            )

        else:
            print_result(result)

        if args.output:
            save_result(result, args.output)

            if not args.json:
                print(f"Result saved to: {args.output}")

        return 0

    except (ValueError, RuntimeError, OSError) as exc:

        print(
            f"Error: {exc}",
            file=sys.stderr
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())