"""CLI semantic search over the persistent Chroma vector index (Lab 3)."""

import argparse
import json
from pathlib import Path
import time
import chromadb
from sentence_transformers import SentenceTransformer
import yaml


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def distance_to_similarity(distance: float, space: str) -> float:
    """Convert Chroma distance metric to a higher-is-better similarity score."""
    if space == "cosine":
        return 1.0 - distance
    if space == "ip":
        return 1.0 - distance
    if space == "l2":
        return 1.0 / (1.0 + distance)
    return 1.0 - distance


class DenseSearcher:
    """Reusable dense vector retriever backed by SentenceTransformers and Chroma."""

    def __init__(self, config_path: Path = Path("config/config.yaml")) -> None:
        self.cfg = load_config(config_path)
        emb_cfg = self.cfg["embeddings"]
        vs_cfg = self.cfg["vector_store"]

        self.model_name = emb_cfg["model_name"]
        self.device = emb_cfg.get("device", "cpu")
        self.normalize_embeddings = bool(emb_cfg.get("normalize_embeddings", True))
        self.query_instruction = emb_cfg.get("query_instruction", "")
        self.space = vs_cfg.get("space", "cosine")
        self.persist_directory = Path(vs_cfg["persist_directory"])
        self.collection_name = vs_cfg["collection_name"]

        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self.client.get_collection(name=self.collection_name)

    def search(
        self,
        query: str,
        top_k: int = 5,
        use_prefix: bool = True,
    ) -> tuple[list[dict], float]:
        start = time.perf_counter()
        encoded_query = (
            f"{self.query_instruction}{query}"
            if use_prefix and self.query_instruction
            else query
        )
        query_vec = self.model.encode(
            [encoded_query],
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )[0].tolist()

        raw = self.collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        ids = raw["ids"][0]
        docs = raw["documents"][0]
        metas = raw["metadatas"][0]
        dists = raw["distances"][0]

        results: list[dict] = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(ids, docs, metas, dists), start=1
        ):
            sim = distance_to_similarity(float(dist), self.space)
            results.append(
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "arxiv_id": meta.get("arxiv_id", ""),
                    "title": meta.get("title", ""),
                    "published": meta.get("published", ""),
                    "similarity": round(sim, 4),
                    "distance": round(float(dist), 4),
                    "text": doc,
                    "snippet": doc[:220].replace("\n", " ").strip()
                    + ("..." if len(doc) > 220 else ""),
                }
            )
        return results, round(latency_ms, 2)


def print_results(query: str, results: list[dict], latency_ms: float, space: str) -> None:
    print("=" * 78)
    print(f"ЗАПИТ: {query}")
    print(f"Метрика: {space} | Знайдено: {len(results)} | Час пошуку: {latency_ms:.2f} мс")
    print("-" * 78)
    for item in results:
        print(
            f"[{item['rank']}] {item['chunk_id']} | "
            f"similarity={item['similarity']:.4f} (dist={item['distance']:.4f})"
        )
        print(f"    Title:   {item['title']}")
        print(f"    Snippet: {item['snippet']}")
    print("=" * 78)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CLI-пошук top-K найближчих чанків у векторному індексі Chroma."
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Пошуковий запит англійською мовою.",
    )
    parser.add_argument(
        "-q",
        "--query",
        dest="query_opt",
        help="Пошуковий запит (альтернатива позиційному аргументу).",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=5,
        help="Кількість результатів для повернення (за замовчуванням 5).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/config.yaml"),
        help="Шлях до файлу конфігурації YAML.",
    )
    parser.add_argument(
        "--no-prefix",
        action="store_true",
        help="Вимкнути інструкційний префікс запиту BGE.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Вивести результат у форматі JSON.",
    )
    args = parser.parse_args()

    query_text = (args.query_opt or args.query or "").strip()
    if not query_text:
        parser.error("Необхідно передати текст запиту (аргументом або через --query).")

    searcher = DenseSearcher(config_path=args.config)
    results, latency_ms = searcher.search(
        query=query_text,
        top_k=args.top_k,
        use_prefix=not args.no_prefix,
    )

    if args.json:
        payload = {
            "query": query_text,
            "top_k": args.top_k,
            "space": searcher.space,
            "latency_ms": latency_ms,
            "results": results,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print_results(query_text, results, latency_ms, searcher.space)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
