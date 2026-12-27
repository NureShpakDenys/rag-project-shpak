"""Evaluate Recall@5, Recall@10, MRR@10 and tune Chroma HNSW parameters (Lab 3)."""

from collections import defaultdict
import gc
import json
from pathlib import Path
import shutil
import time
import chromadb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer
import yaml


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def load_eval_set(eval_path: Path) -> list[dict]:
    records: list[dict] = []
    with eval_path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_vectors_from_chroma(persist_dir: Path, collection_name: str):
    """Reuse already computed embeddings from the Lab 3 Chroma index."""
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_collection(name=collection_name)
    data = collection.get(include=["embeddings", "metadatas"])
    ids = data["ids"]
    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    metadatas = data["metadatas"]
    del collection
    del client
    gc.collect()
    return ids, embeddings, metadatas


def build_temp_collection(
    exp_dir: Path,
    name: str,
    ids: list[str],
    embeddings: np.ndarray,
    space: str,
    hnsw_m: int,
    ef_construction: int,
    ef_search: int,
):
    col_dir = exp_dir / name
    if col_dir.exists():
        shutil.rmtree(col_dir)
    col_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(col_dir))
    collection = client.create_collection(
        name=f"exp_{name}",
        configuration={
            "hnsw": {
                "space": space,
                "max_neighbors": hnsw_m,
                "ef_construction": ef_construction,
                "ef_search": ef_search,
            }
        },
    )
    batch_size = 500
    emb_list = embeddings.tolist()
    for start in range(0, len(ids), batch_size):
        end = min(start + batch_size, len(ids))
        collection.add(
            ids=ids[start:end],
            embeddings=emb_list[start:end],
        )
    return client, collection


def evaluate_config(
    collection,
    eval_records: list[dict],
    query_embeddings: np.ndarray,
    top_k: int = 10,
) -> tuple[dict, list[dict]]:
    r1_hits = 0
    r5_hits = 0
    r10_hits = 0
    mrr_sum = 0.0
    latencies_ms: list[float] = []
    per_query: list[dict] = []

    for rec, qvec in zip(eval_records, query_embeddings):
        target = rec["relevant_chunk_id"]
        t0 = time.perf_counter()
        raw = collection.query(
            query_embeddings=[qvec.tolist()],
            n_results=top_k,
            include=["distances"],
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        found_ids = raw["ids"][0]
        rank = found_ids.index(target) + 1 if target in found_ids else None

        hit1 = int(rank is not None and rank <= 1)
        hit5 = int(rank is not None and rank <= 5)
        hit10 = int(rank is not None and rank <= 10)
        rr = (1.0 / rank) if rank is not None else 0.0

        r1_hits += hit1
        r5_hits += hit5
        r10_hits += hit10
        mrr_sum += rr

        per_query.append(
            {
                "query_id": rec["query_id"],
                "query_type": rec["query_type"],
                "relevant_chunk_id": target,
                "rank": rank,
                "hit_at_1": bool(hit1),
                "hit_at_5": bool(hit5),
                "hit_at_10": bool(hit10),
                "reciprocal_rank": round(rr, 4),
                "top1_predicted": found_ids[0] if found_ids else "",
            }
        )

    n = len(eval_records)
    metrics = {
        "recall_at_1": round(r1_hits / n, 4),
        "recall_at_5": round(r5_hits / n, 4),
        "recall_at_10": round(r10_hits / n, 4),
        "mrr_at_10": round(mrr_sum / n, 4),
        "hits_at_1": r1_hits,
        "hits_at_5": r5_hits,
        "hits_at_10": r10_hits,
        "total_queries": n,
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
    }
    return metrics, per_query


def breakdown_by_type(per_query: list[dict]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in per_query:
        groups[row["query_type"]].append(row)

    out = {}
    for qtype, rows in sorted(groups.items()):
        n = len(rows)
        out[qtype] = {
            "count": n,
            "recall_at_1": round(sum(r["hit_at_1"] for r in rows) / n, 4),
            "recall_at_5": round(sum(r["hit_at_5"] for r in rows) / n, 4),
            "recall_at_10": round(sum(r["hit_at_10"] for r in rows) / n, 4),
            "mrr_at_10": round(sum(r["reciprocal_rank"] for r in rows) / n, 4),
        }
    return out


def plot_experiments(experiments: list[dict], out_path: Path) -> None:
    labels = [e["label"] for e in experiments]
    r5 = [e["metrics"]["recall_at_5"] * 100 for e in experiments]
    r10 = [e["metrics"]["recall_at_10"] * 100 for e in experiments]
    mrr = [e["metrics"]["mrr_at_10"] * 100 for e in experiments]

    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    b1 = ax.bar(x - width, r5, width, label="Recall@5", color="#2b6cb0")
    b2 = ax.bar(x, r10, width, label="Recall@10", color="#38a169")
    b3 = ax.bar(x + width, mrr, width, label="MRR@10", color="#dd6b20")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("Значення метрики, %", fontsize=11)
    ax.set_title("Порівняння конфігурацій векторного індексу Chroma (25 запитів)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_by_query_type(by_type: dict, best_label: str, out_path: Path) -> None:
    type_names = {
        "terminological": "Термінологічні",
        "conceptual_paraphrase": "Перефразовані",
        "method_benchmark": "Метод / бенчмарк",
    }
    keys = list(by_type.keys())
    labels = [f"{type_names.get(k, k)} (n={by_type[k]['count']})" for k in keys]
    r1 = [by_type[k]["recall_at_1"] * 100 for k in keys]
    r5 = [by_type[k]["recall_at_5"] * 100 for k in keys]
    r10 = [by_type[k]["recall_at_10"] * 100 for k in keys]

    x = np.arange(len(labels))
    width = 0.24

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar(x - width, r1, width, label="Recall@1", color="#805ad5")
    b2 = ax.bar(x, r5, width, label="Recall@5", color="#2b6cb0")
    b3 = ax.bar(x + width, r10, width, label="Recall@10", color="#38a169")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_ylabel("Значення метрики, %", fontsize=11)
    ax.set_title(f"Якість пошуку за типами запитів ({best_label})", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> int:
    cfg = load_config(Path("config/config.yaml"))
    emb_cfg = cfg["embeddings"]
    vs_cfg = cfg["vector_store"]
    ev_cfg = cfg["evaluation"]

    persist_dir = Path(vs_cfg["persist_directory"])
    collection_name = vs_cfg["collection_name"]
    eval_path = Path(ev_cfg["eval_set_path"])
    results_path = Path(ev_cfg["results_path"])
    figures_dir = Path(ev_cfg["figures_dir"])
    exp_dir = Path(ev_cfg["experiments_dir"])

    figures_dir.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    print("[INFO] Завантаження оцінювального набору...")
    eval_records = load_eval_set(eval_path)
    queries = [r["query"] for r in eval_records]
    print(f"[INFO] Завантажено {len(eval_records)} запитів.")

    print("[INFO] Вилучення готових векторів із data/chroma_db...")
    ids, doc_embs, _ = load_vectors_from_chroma(persist_dir, collection_name)
    print(f"[INFO] Отримано {len(ids)} векторів (shape={doc_embs.shape}).")

    model_name = emb_cfg["model_name"]
    query_prefix = emb_cfg.get("query_instruction", "")
    normalize = bool(emb_cfg.get("normalize_embeddings", True))

    print(f"[INFO] Кодування 25 запитів моделлю {model_name}...")
    model = SentenceTransformer(model_name, device=emb_cfg.get("device", "cpu"))
    q_with_prefix = model.encode(
        [f"{query_prefix}{q}" for q in queries],
        normalize_embeddings=normalize,
        convert_to_numpy=True,
    )
    q_no_prefix = model.encode(
        queries,
        normalize_embeddings=normalize,
        convert_to_numpy=True,
    )

    configs = [
        {"name": "cosine_no_prefix", "label": "cosine, no prefix", "space": "cosine", "m": 16, "ef_c": 100, "ef_s": 100, "use_prefix": False},
        {"name": "cosine_m8_ef20", "label": "cosine, M=8, ef=20", "space": "cosine", "m": 8, "ef_c": 50, "ef_s": 20, "use_prefix": True},
        {"name": "cosine_m16_ef50", "label": "cosine, M=16, ef=50", "space": "cosine", "m": 16, "ef_c": 100, "ef_s": 50, "use_prefix": True},
        {"name": "cosine_m16_ef100", "label": "cosine, M=16, ef=100*", "space": "cosine", "m": 16, "ef_c": 100, "ef_s": 100, "use_prefix": True},
        {"name": "cosine_m32_ef200", "label": "cosine, M=32, ef=200", "space": "cosine", "m": 32, "ef_c": 200, "ef_s": 200, "use_prefix": True},
        {"name": "l2_m16_ef100", "label": "l2, M=16, ef=100", "space": "l2", "m": 16, "ef_c": 100, "ef_s": 100, "use_prefix": True},
        {"name": "ip_m16_ef100", "label": "ip, M=16, ef=100", "space": "ip", "m": 16, "ef_c": 100, "ef_s": 100, "use_prefix": True},
    ]

    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    experiments = []
    print("\n=== ЕКСПЕРИМЕНТИ З ПАРАМЕТРАМИ ПОШУКУ (Chroma HNSW) ===")
    print(f"{'Конфігурація':<24} | {'R@1':>6} | {'R@5':>6} | {'R@10':>6} | {'MRR@10':>6} | {'Сер. мс':>7}")
    print("-" * 72)

    for c in configs:
        q_vecs = q_with_prefix if c["use_prefix"] else q_no_prefix
        client, col = build_temp_collection(
            exp_dir=exp_dir,
            name=c["name"],
            ids=ids,
            embeddings=doc_embs,
            space=c["space"],
            hnsw_m=c["m"],
            ef_construction=c["ef_c"],
            ef_search=c["ef_s"],
        )
        metrics, per_query = evaluate_config(col, eval_records, q_vecs, top_k=10)
        by_type = breakdown_by_type(per_query)

        experiments.append(
            {
                "name": c["name"],
                "label": c["label"],
                "params": {
                    "space": c["space"],
                    "max_neighbors": c["m"],
                    "ef_construction": c["ef_c"],
                    "ef_search": c["ef_s"],
                    "use_query_prefix": c["use_prefix"],
                },
                "metrics": metrics,
                "by_query_type": by_type,
                "per_query": per_query,
            }
        )

        print(
            f"{c['label']:<24} | "
            f"{metrics['recall_at_1']*100:5.1f}% | "
            f"{metrics['recall_at_5']*100:5.1f}% | "
            f"{metrics['recall_at_10']*100:5.1f}% | "
            f"{metrics['mrr_at_10']*100:5.1f}% | "
            f"{metrics['avg_latency_ms']:7.2f}"
        )

        del col
        del client
        gc.collect()

    # Clean up temporary experiment indices
    shutil.rmtree(exp_dir, ignore_errors=True)

    # Best configuration: prioritize Recall@5, Recall@10, MRR@10, then lower latency
    best = max(
        experiments,
        key=lambda e: (
            e["metrics"]["recall_at_5"],
            e["metrics"]["recall_at_10"],
            e["metrics"]["mrr_at_10"],
            -e["metrics"]["avg_latency_ms"],
        ),
    )

    print("-" * 72)
    print(f"НАЙКРАЩА КОНФІГУРАЦІЯ: {best['label']}")
    print(
        f"  Recall@1={best['metrics']['recall_at_1']*100:.1f}% "
        f"({best['metrics']['hits_at_1']}/{best['metrics']['total_queries']}), "
        f"Recall@5={best['metrics']['recall_at_5']*100:.1f}% "
        f"({best['metrics']['hits_at_5']}/{best['metrics']['total_queries']}), "
        f"Recall@10={best['metrics']['recall_at_10']*100:.1f}% "
        f"({best['metrics']['hits_at_10']}/{best['metrics']['total_queries']}), "
        f"MRR@10={best['metrics']['mrr_at_10']*100:.1f}%, "
        f"avg={best['metrics']['avg_latency_ms']:.2f} мс"
    )

    misses = [r for r in best["per_query"] if not r["hit_at_5"]]
    if misses:
        print(f"ПРОМАХИ ПОЗА TOP-5 ({len(misses)}):")
        for m in misses:
            print(f"  - {m['query_id']} ({m['query_type']}): target={m['relevant_chunk_id']}, rank={m['rank']}, top1={m['top1_predicted']}")
    else:
        print("ПРОМАХІВ ПОЗА TOP-5 НЕМАЄ.")

    plot_experiments(experiments, figures_dir / "retrieval_experiments_recall.png")
    plot_by_query_type(best["by_query_type"], best["label"], figures_dir / "recall_by_query_type.png")

    payload = {
        "model_name": model_name,
        "num_vectors": len(ids),
        "num_queries": len(eval_records),
        "best_config": {
            "name": best["name"],
            "label": best["label"],
            "params": best["params"],
            "metrics": best["metrics"],
            "by_query_type": best["by_query_type"],
        },
        "experiments": experiments,
    }
    results_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[INFO] Результати збережено у {results_path}")
    print(f"[INFO] Графіки збережено у {figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
