import argparse
import json
import re
import time
from pathlib import Path

import yaml
from rank_bm25 import BM25Okapi


class BM25Searcher:
    """Розріджений пошук за алгоритмом BM25."""

    def __init__(
        self,
        config_path: Path = Path("config/config.yaml")
    ) -> None:

        with open(config_path, encoding="utf-8") as file:
            config = yaml.safe_load(file)

        retrieval = config["retrieval"]
        bm25_config = retrieval["bm25"]

        self.lowercase = bm25_config["lowercase"]
        self.default_top_k = retrieval["default_top_k"]

        chunks_path = Path(
            config["vector_store"]["chunks_path"]
        )

        with open(chunks_path, encoding="utf-8") as file:
            self.chunks = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        if not self.chunks:
            raise ValueError("The corpus is empty.")

        chunk_ids = {
            chunk["chunk_id"]
            for chunk in self.chunks
        }

        if len(chunk_ids) != len(self.chunks):
            raise ValueError("Duplicate chunk IDs detected.")

        tokenized_corpus = [
            self.tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.index = BM25Okapi(
            tokenized_corpus,
            k1=bm25_config["k1"],
            b=bm25_config["b"]
        )

    def tokenize(self, text: str) -> list[str]:
        """Нормалізація та токенізація тексту."""

        if self.lowercase:
            text = text.lower()

        return re.findall(r"\b\w+\b", text)

    def search(
        self,
        query: str,
        top_k: int | None = None
    ) -> tuple[list[dict], float]:

        if top_k is None:
            top_k = self.default_top_k

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        start = time.perf_counter()

        tokens = self.tokenize(query)

        if not tokens:
            return [], round(
                (time.perf_counter() - start) * 1000, 2
            )

        scores = self.index.get_scores(tokens)

        ranked_indices = sorted(
            (
                i for i, score in enumerate(scores)
                if score > 0
            ),
            key=lambda i: (
                -float(scores[i]),
                self.chunks[i]["chunk_id"]
            )
        )[:top_k]

        results = []

        for rank, index in enumerate(
            ranked_indices, start=1
        ):
            chunk = self.chunks[index]
            text = chunk["text"]

            results.append(
                {
                    "rank": rank,
                    "chunk_id": chunk["chunk_id"],
                    "arxiv_id": chunk["arxiv_id"],
                    "title": chunk["title"],
                    "published": chunk["published"],
                    "bm25_score": round(
                        float(scores[index]), 4
                    ),
                    "text": text,
                    "snippet": (
                        text[:220].replace("\n", " ").strip()
                        + ("..." if len(text) > 220 else "")
                    ),
                }
            )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        return results, round(latency_ms, 2)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="BM25 lexical retrieval"
    )

    parser.add_argument(
        "--query",
        required=True,
        help="Search query"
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

    searcher = BM25Searcher()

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
    print("BM25 RETRIEVAL")
    print(f"Query: {args.query}")
    print(f"Corpus size: {len(searcher.chunks)}")
    print(f"Results: {len(results)}")
    print(f"Search time: {latency} ms")
    print("-" * 78)

    for item in results:
        print(
            f"[{item['rank']}] {item['chunk_id']} | "
            f"BM25 score={item['bm25_score']}"
        )
        print(f"    Title: {item['title']}")
        print(f"    Snippet: {item['snippet']}")
        print()

    print("=" * 78)


if __name__ == "__main__":
    main()