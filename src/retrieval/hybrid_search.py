import argparse
import json
import time
from pathlib import Path

import yaml

from src.embeddings.search import DenseSearcher
from src.retrieval.bm25_search import BM25Searcher


def reciprocal_rank_fusion(
    dense_results: list[dict],
    bm25_results: list[dict],
    k: int = 60,
    top_k: int = 5
) -> list[dict]:
    """Об'єднання результатів пошуку за алгоритмом RRF."""

    if k <= 0 or top_k <= 0:
        raise ValueError("k and top_k must be positive.")

    documents = {}

    for source, results in (
        ("dense", dense_results),
        ("bm25", bm25_results)
    ):
        seen = set()

        for rank, item in enumerate(results, start=1):
            chunk_id = item["chunk_id"]

            if chunk_id in seen:
                raise ValueError(
                    f"Duplicate chunk in {source}: {chunk_id}"
                )

            seen.add(chunk_id)

            if chunk_id not in documents:
                documents[chunk_id] = {
                    "chunk_id": chunk_id,
                    "arxiv_id": item["arxiv_id"],
                    "title": item["title"],
                    "published": item["published"],
                    "text": item["text"],
                    "snippet": item["snippet"],
                    "dense_rank": None,
                    "bm25_rank": None,
                    "rrf_score": 0.0
                }

            documents[chunk_id][f"{source}_rank"] = rank

            documents[chunk_id]["rrf_score"] += (
                1.0 / (k + rank)
            )

    ranked = sorted(
        documents.values(),
        key=lambda item: (
            -item["rrf_score"],
            item["chunk_id"]
        )
    )[:top_k]

    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
        item["rrf_score"] = round(
            item["rrf_score"], 8
        )

    return ranked


class HybridSearcher:
    """Гібридний пошук Dense + BM25 + RRF."""

    def __init__(
        self,
        config_path: Path = Path("config/config.yaml")
    ) -> None:

        with open(config_path, encoding="utf-8") as file:
            config = yaml.safe_load(file)

        retrieval = config["retrieval"]

        self.default_top_k = retrieval["default_top_k"]
        self.candidate_top_k = retrieval["candidate_top_k"]
        self.rrf_k = retrieval["hybrid"]["rrf_k"]
        self.use_prefix = retrieval["dense"]["use_prefix"]

        self.dense = DenseSearcher(config_path)
        self.bm25 = BM25Searcher(config_path)

    def search(
        self,
        query: str,
        top_k: int | None = None
    ) -> tuple[list[dict], float]:

        if top_k is None:
            top_k = self.default_top_k

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not query.strip():
            return [], 0.0

        candidates = max(
            self.candidate_top_k,
            top_k
        )

        start = time.perf_counter()

        dense_results, _ = self.dense.search(
            query=query,
            top_k=candidates,
            use_prefix=self.use_prefix
        )

        bm25_results, _ = self.bm25.search(
            query=query,
            top_k=candidates
        )

        results = reciprocal_rank_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            k=self.rrf_k,
            top_k=top_k
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        return results, round(latency_ms, 2)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Hybrid retrieval using RRF"
    )

    parser.add_argument(
        "--query",
        required=True
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=None
    )

    parser.add_argument(
        "--json",
        action="store_true"
    )

    args = parser.parse_args()

    searcher = HybridSearcher()

    results, latency = searcher.search(
        query=args.query,
        top_k=args.top_k
    )

    if args.json:
        print(
            json.dumps(
                {
                    "query": args.query,
                    "latency_ms": latency,
                    "results": results
                },
                ensure_ascii=False,
                indent=2
            )
        )
        return

    print("=" * 78)
    print("HYBRID RETRIEVAL (DENSE + BM25 + RRF)")
    print(f"Query: {args.query}")
    print(f"RRF k: {searcher.rrf_k}")
    print(f"Results: {len(results)}")
    print(f"Search time: {latency} ms")
    print("-" * 78)

    for item in results:
        print(
            f"[{item['rank']}] {item['chunk_id']}"
            f" | RRF={item['rrf_score']:.8f}"
        )

        print(
            f"    Dense rank: {item['dense_rank']}"
            f" | BM25 rank: {item['bm25_rank']}"
        )

        print(f"    Title: {item['title']}")
        print()

    print("=" * 78)


if __name__ == "__main__":
    main()