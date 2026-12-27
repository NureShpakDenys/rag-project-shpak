"""Build a persistent Chroma vector index over data/chunks.jsonl using BGE embeddings."""

import argparse
import gc
import json
from pathlib import Path
import shutil
import time
import chromadb
from sentence_transformers import SentenceTransformer
import yaml


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def load_chunks(chunks_path: Path) -> list[dict]:
    chunks: list[dict] = []
    with chunks_path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def get_dir_size_bytes(directory: Path) -> tuple[int, list[dict]]:
    total_bytes = 0
    files_info: list[dict] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            size = path.stat().st_size
            total_bytes += size
            files_info.append(
                {
                    "path": str(path.relative_to(directory)).replace("\\", "/"),
                    "size_bytes": size,
                    "size_mb": round(size / (1024 * 1024), 4),
                }
            )
    return total_bytes, files_info


def build_vector_index(config_path: Path) -> dict:
    total_start = time.perf_counter()
    cfg = load_config(config_path)

    emb_cfg = cfg["embeddings"]
    vs_cfg = cfg["vector_store"]

    chunks_path = Path(vs_cfg["chunks_path"])
    persist_dir = Path(vs_cfg["persist_directory"])
    stats_path = Path(vs_cfg["index_stats_path"])
    collection_name = vs_cfg["collection_name"]

    model_name = emb_cfg["model_name"]
    expected_dim = int(emb_cfg["dimension"])
    device = emb_cfg.get("device", "cpu")
    batch_size = int(emb_cfg.get("batch_size", 64))
    normalize_embeddings = bool(emb_cfg.get("normalize_embeddings", True))

    space = vs_cfg.get("space", "cosine")
    hnsw_m = int(vs_cfg.get("hnsw_m", 16))
    hnsw_construction_ef = int(vs_cfg.get("hnsw_construction_ef", 100))
    hnsw_search_ef = int(vs_cfg.get("hnsw_search_ef", 100))

    print(f"[INFO] Зчитування чанків із {chunks_path}...")
    chunks = load_chunks(chunks_path)
    texts = [c["text"] for c in chunks]
    print(f"[INFO] Завантажено {len(chunks)} чанків.")

    print(f"[INFO] Завантаження моделі ембедингів {model_name} (device={device})...")
    model_start = time.perf_counter()
    model = SentenceTransformer(model_name, device=device)
    model_load_sec = time.perf_counter() - model_start

    print(
        f"[INFO] Кодування {len(texts)} чанків "
        f"(batch_size={batch_size}, normalize={normalize_embeddings})..."
    )
    encode_start = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    encode_sec = time.perf_counter() - encode_start

    num_vectors, actual_dim = embeddings.shape
    if actual_dim != expected_dim:
        raise ValueError(
            f"Очікувана розмірність {expected_dim}, але модель повернула {actual_dim}"
        )

    if persist_dir.exists():
        print(f"[INFO] Очищення попереднього каталогу індексу {persist_dir}...")
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[INFO] Створення колекції Chroma '{collection_name}' "
        f"(space={space}, M={hnsw_m}, ef_construction={hnsw_construction_ef}, "
        f"ef_search={hnsw_search_ef})..."
    )
    index_start = time.perf_counter()
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.create_collection(
        name=collection_name,
        configuration={
            "hnsw": {
                "space": space,
                "ef_construction": hnsw_construction_ef,
                "ef_search": hnsw_search_ef,
                "max_neighbors": hnsw_m,
            }
        },
    )

    upsert_batch = 500
    for start in range(0, len(chunks), upsert_batch):
        end = min(start + upsert_batch, len(chunks))
        batch_chunks = chunks[start:end]
        batch_ids = [c["chunk_id"] for c in batch_chunks]
        batch_docs = [c["text"] for c in batch_chunks]
        batch_embs = embeddings[start:end].tolist()
        batch_metas = [
            {
                "chunk_id": str(c["chunk_id"]),
                "arxiv_id": str(c["arxiv_id"]),
                "chunk_index": int(c["chunk_index"]),
                "title": str(c["title"]),
                "published": str(c["published"]),
                "token_count": int(c["token_count"]),
                "word_count": int(c["word_count"]),
                "char_count": int(c["char_count"]),
            }
            for c in batch_chunks
        ]
        collection.add(
            ids=batch_ids,
            embeddings=batch_embs,
            documents=batch_docs,
            metadatas=batch_metas,
        )
        print(f"  -> проіндексовано {end} / {len(chunks)} чанків")

    indexed_count = collection.count()
    index_sec = time.perf_counter() - index_start
    total_sec = time.perf_counter() - total_start

    # Release client reference before measuring final disk footprint
    del collection
    del client
    gc.collect()

    disk_bytes, files_info = get_dir_size_bytes(persist_dir)
    disk_mb = disk_bytes / (1024 * 1024)
    chunks_per_sec = num_vectors / encode_sec if encode_sec > 0 else 0.0

    stats = {
        "project_version": cfg["project"]["version"],
        "model_name": model_name,
        "device": device,
        "normalize_embeddings": normalize_embeddings,
        "query_instruction": emb_cfg.get("query_instruction", ""),
        "vector_store": vs_cfg["provider"],
        "collection_name": collection_name,
        "persist_directory": str(persist_dir).replace("\\", "/"),
        "hnsw_parameters": {
            "space": space,
            "max_neighbors": hnsw_m,
            "ef_construction": hnsw_construction_ef,
            "ef_search": hnsw_search_ef,
        },
        "num_vectors": int(indexed_count),
        "embedding_dimension": int(actual_dim),
        "model_load_sec": round(model_load_sec, 2),
        "encode_sec": round(encode_sec, 2),
        "index_build_sec": round(index_sec, 2),
        "total_sec": round(total_sec, 2),
        "encode_throughput_chunks_per_sec": round(chunks_per_sec, 2),
        "disk_size_bytes": int(disk_bytes),
        "disk_size_mb": round(disk_mb, 2),
        "github_limit_ok": disk_mb < 100.0,
        "files": files_info,
    }

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== ПІДСУМОК ПОБУДОВИ ВЕКТОРНОГО ІНДЕКСУ ЛБ3 ===")
    print(f"Модель ембедингів:   {model_name} (dim={actual_dim}, device={device})")
    print(f"Векторне сховище:    Chroma ({persist_dir}, колекція '{collection_name}')")
    print(
        f"Параметри HNSW:      space={space}, M={hnsw_m}, "
        f"ef_construction={hnsw_construction_ef}, ef_search={hnsw_search_ef}"
    )
    print(f"Проіндексовано:      {indexed_count} векторів")
    print(
        f"Час кодування:       {encode_sec:.2f} с "
        f"({chunks_per_sec:.2f} чанків/с)"
    )
    print(f"Час запису в Chroma: {index_sec:.2f} с")
    print(f"Загальний час:       {total_sec:.2f} с")
    print(
        f"Розмір на диску:     {disk_mb:.2f} МБ "
        f"({'< 100 МБ, придатний для Git' if disk_mb < 100.0 else '>= 100 МБ, потрібен Git LFS'})"
    )
    print(f"Статистика:          {stats_path}")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Побудова векторного індексу Chroma над data/chunks.jsonl."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/config.yaml"),
        help="Шлях до файлу конфігурації YAML.",
    )
    args = parser.parse_args()
    build_vector_index(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
