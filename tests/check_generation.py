from src.retrieval.hybrid_search import HybridSearcher
from src.generation.generator import GeminiGenerator


def main():

    searcher = HybridSearcher()
    generator = GeminiGenerator()

    queries = [
        (
            "What risks arise when injecting new factual "
            "knowledge into pretrained language models "
            "through low-rank adapters?"
        ),
        (
            "How do the Open Floor Protocol and Total "
            "Hallucination Score coordinate multi-agent "
            "hallucination mitigation?"
        ),
        (
            "How can I prepare traditional Italian "
            "lasagna at home?"
        )
    ]

    for index, query in enumerate(queries, start=1):

        print("\n" + "=" * 78)
        print(f"GENERATION EXAMPLE {index}")
        print("=" * 78)

        print("Query:", query)

        chunks, retrieval_ms = searcher.search(
            query=query,
            top_k=generator.top_k
        )

        result = generator.generate(
            query=query,
            chunks=chunks
        )

        print("Model:", result["model"])
        print("Status:", result["status"])
        print("Retrieval time:", retrieval_ms, "ms")
        print(
            "Generation time:",
            result["generation_ms"],
            "ms"
        )

        print("-" * 78)
        print("ANSWER")
        print("-" * 78)

        print(result["answer"])

        print("-" * 78)
        print("RETRIEVED SOURCES")
        print("-" * 78)

        for number, source in result["sources"].items():

            print(
                f"[{number}] {source['chunk_id']}"
            )

            print(f"    {source['title']}")

        print("=" * 78)


if __name__ == "__main__":
    main()