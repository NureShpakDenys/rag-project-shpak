import argparse
import html
import json
import random
import re
import statistics
import sys
import time
import unicodedata
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import requests
import tiktoken
import yaml
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

STOPWORDS = {
    "the", "and", "for", "that", "with", "are", "this", "from", "our", "which",
    "can", "have", "has", "not", "their", "been", "into", "more", "also", "these",
    "such", "was", "were", "than", "between", "over", "its", "they", "them", "but",
    "may", "will", "would", "could", "should", "about", "each", "all", "other",
    "both", "only", "most", "while", "where", "when", "how", "what", "who", "there",
    "here", "then", "thus", "therefore", "however", "within", "across", "through",
    "under", "during", "without", "via", "per", "onto", "upon", "some", "any",
    "many", "much", "few", "very", "well", "still", "even", "just", "being", "does",
    "did", "doing", "had", "having", "because", "since", "until", "although",
    "though", "whereas", "whether", "further", "furthermore", "moreover", "often",
    "usually", "especially", "using", "used", "use", "based", "show", "shows",
    "shown", "one", "two", "three", "first", "second", "new", "high", "large",
    "well", "make", "out", "into", "existing", "different", "various", "while",
}


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def format_arxiv_date(date_str: str, end_of_day: bool = False) -> str:
    clean = date_str.replace("-", "")
    return f"{clean}2359" if end_of_day else f"{clean}0000"


def fetch_arxiv_documents(
    base_url: str,
    category: str,
    date_from: str,
    date_to: str,
    max_documents: int,
    raw_cache_path: Path,
    force_download: bool = False,
) -> list[dict[str, Any]]:
    if raw_cache_path.exists() and not force_download:
        print(f"[INFO] Використовую кешований сирий корпус: {raw_cache_path}")
        docs = []
        with raw_cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    docs.append(json.loads(line))
        return docs[:max_documents]

    api_url = base_url.replace("http://", "https://")
    start_date = format_arxiv_date(date_from, end_of_day=False)
    end_date = format_arxiv_date(date_to, end_of_day=True)
    search_query = f"cat:{category}+AND+submittedDate:[{start_date}+TO+{end_date}]"

    headers = {
        "User-Agent": "ArXiv-CL-Research-Assistant/0.2 (NURE Educational RAG Project)"
    }

    documents: list[dict[str, Any]] = []
    batch_size = 500
    start = 0

    print(
        f"[INFO] Завантаження до {max_documents} анотацій arXiv "
        f"({category}, {date_from}..{date_to})..."
    )

    while len(documents) < max_documents:
        current_batch = min(batch_size, max_documents - len(documents))
        # Збираємо URL напряму, щоб уникнути некоректного кодування '+' та ':' у arXiv API
        url = (
            f"{api_url}?search_query={search_query}"
            f"&start={start}&max_results={current_batch}"
            f"&sortBy=submittedDate&sortOrder=ascending"
        )

        xml_text = None
        for attempt in range(1, 6):
            try:
                resp = requests.get(url, headers=headers, timeout=60)
                if resp.status_code == 200 and resp.text.strip():
                    xml_text = resp.text
                    break
                print(
                    f"[WARN] HTTP {resp.status_code} (спроба {attempt}/5), "
                    f"чекаю {attempt * 4} с..."
                )
            except requests.RequestException as exc:
                print(f"[WARN] Помилка мережі ({exc}), спроба {attempt}/5...")
            time.sleep(attempt * 4)

        if xml_text is None:
            raise RuntimeError("Не вдалося завантажити батч з arXiv API після 5 спроб.")

        root = ET.fromstring(xml_text)
        entries = root.findall("atom:entry", ATOM_NS)
        if not entries:
            print("[INFO] Досягнуто кінця видачі arXiv API.")
            break

        for entry in entries:
            entry_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
            arxiv_id = entry_id.split("/abs/")[-1] if "/abs/" in entry_id else entry_id
            title = entry.findtext("atom:title", default="", namespaces=ATOM_NS) or ""
            summary = entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or ""
            published = (entry.findtext("atom:published", default="", namespaces=ATOM_NS) or "").strip()

            documents.append(
                {
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "summary": summary,
                    "published": published,
                }
            )

        print(f"  -> завантажено {len(documents)} / {max_documents} документів")
        start += len(entries)

        if len(documents) < max_documents:
            time.sleep(3.5)

    raw_cache_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_cache_path.open("w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    return documents


def clean_text(raw_text: str) -> str:
    # 1. Нормалізація кодування в UTF-8 та Unicode NFC
    text = raw_text.encode("utf-8", errors="ignore").decode("utf-8")
    text = unicodedata.normalize("NFC", text)
    # 2. Декодування HTML-сутностей та видалення HTML-розмітки
    text = html.unescape(text)
    text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    # 3. Нормалізація пробілів і переносів рядків
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_corpus(
    raw_docs: list[dict[str, Any]], min_length_chars: int
) -> tuple[list[dict[str, Any]], int, int]:
    cleaned_docs: list[dict[str, Any]] = []
    seen_base_ids: set[str] = set()
    duplicates_removed = 0
    filtered_short = 0

    for doc in raw_docs:
        raw_id = doc.get("arxiv_id", "").strip()
        base_id = re.sub(r"v\d+$", "", raw_id)
        if not raw_id or base_id in seen_base_ids:
            duplicates_removed += 1
            continue
        seen_base_ids.add(base_id)

        title_clean = clean_text(doc.get("title", ""))
        summary_clean = clean_text(doc.get("summary", ""))
        full_text = f"{title_clean}. {summary_clean}".strip() if title_clean else summary_clean

        if len(full_text) < min_length_chars:
            filtered_short += 1
            continue

        cleaned_docs.append(
            {
                "arxiv_id": raw_id,
                "title": title_clean,
                "published": doc.get("published", ""),
                "text": full_text,
            }
        )

    return cleaned_docs, duplicates_removed, filtered_short


def chunk_corpus(
    cleaned_docs: list[dict[str, Any]],
    chunk_size_tokens: int,
    overlap_ratio: float,
) -> tuple[list[dict[str, Any]], int]:
    encoding = tiktoken.get_encoding("cl100k_base")
    overlap_tokens = round(chunk_size_tokens * overlap_ratio)
    step = max(1, chunk_size_tokens - overlap_tokens)

    chunks: list[dict[str, Any]] = []

    for doc in cleaned_docs:
        tokens = encoding.encode(doc["text"])
        if not tokens:
            continue

        start = 0
        chunk_index = 0
        while start < len(tokens):
            end = min(start + chunk_size_tokens, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = encoding.decode(chunk_tokens).strip()

            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": f"{doc['arxiv_id']}::chunk_{chunk_index:03d}",
                        "arxiv_id": doc["arxiv_id"],
                        "chunk_index": chunk_index,
                        "title": doc["title"],
                        "published": doc["published"],
                        "text": chunk_text,
                        "token_count": len(chunk_tokens),
                        "word_count": len(chunk_text.split()),
                        "char_count": len(chunk_text),
                    }
                )
                chunk_index += 1

            if end >= len(tokens):
                break
            start += step

    return chunks, overlap_tokens


def save_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def save_random_sample(
    cleaned_docs: list[dict[str, Any]], sample_path: Path, n: int = 10, seed: int = 42
) -> None:
    rng = random.Random(seed)
    sample_size = min(n, len(cleaned_docs))
    sample = rng.sample(cleaned_docs, sample_size)

    sample_path.parent.mkdir(parents=True, exist_ok=True)
    with sample_path.open("w", encoding="utf-8") as f:
        f.write(f"Випадкова вибірка {sample_size} очищених документів (seed={seed})\n")
        f.write("=" * 80 + "\n\n")
        for idx, doc in enumerate(sample, start=1):
            words = len(doc["text"].split())
            chars = len(doc["text"])
            f.write(f"[{idx}] arxiv_id: {doc['arxiv_id']} | published: {doc['published']}\n")
            f.write(f"Довжина: {words} слів, {chars} символів\n")
            f.write(f"Текст: {doc['text']}\n")
            f.write("-" * 80 + "\n\n")


def compute_top_words(cleaned_docs: list[dict[str, Any]], top_n: int = 20) -> list[list[Any]]:
    counter: Counter[str] = Counter()
    for doc in cleaned_docs:
        words = re.findall(r"\b[a-zA-Z]{3,}\b", doc["text"].lower())
        filtered = [w for w in words if w not in STOPWORDS]
        counter.update(filtered)
    return [[word, count] for word, count in counter.most_common(top_n)]


def summarize_distribution(values: list[int]) -> dict[str, float]:
    if not values:
        return {"min": 0, "mean": 0.0, "median": 0.0, "max": 0}
    return {
        "min": int(min(values)),
        "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2),
        "max": int(max(values)),
    }


def generate_plots(
    chunks: list[dict[str, Any]],
    top_words: list[list[Any]],
    figures_dir: Path,
    chunk_size_limit: int,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Гістограма розподілу довжин чанків у токенах
    token_counts = [c["token_count"] for c in chunks]
    mean_tokens = statistics.mean(token_counts)

    plt.figure(figsize=(8, 4.5), dpi=150)
    plt.hist(token_counts, bins=30, color="#2B6CB0", edgecolor="white", alpha=0.9)
    plt.axvline(
        mean_tokens,
        color="#E53E3E",
        linestyle="--",
        linewidth=1.6,
        label=f"Середнє: {mean_tokens:.1f} токенів",
    )
    plt.axvline(
        chunk_size_limit,
        color="#2F855A",
        linestyle=":",
        linewidth=1.6,
        label=f"Ліміт чанка: {chunk_size_limit} токенів",
    )
    plt.title("Розподіл довжини чанків корпусу arXiv cs.CL")
    plt.xlabel("Довжина чанка (кількість токенів, cl100k_base)")
    plt.ylabel("Кількість чанків")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "chunk_length_distribution.png")
    plt.close()

    # 2. Топ-20 найчастотніших слів
    words = [item[0] for item in reversed(top_words)]
    counts = [item[1] for item in reversed(top_words)]

    plt.figure(figsize=(8, 5.5), dpi=150)
    bars = plt.barh(words, counts, color="#3182CE", alpha=0.9)
    plt.title("Топ-20 найчастотніших змістовних слів корпусу arXiv cs.CL")
    plt.xlabel("Частота появи у корпусі")
    plt.ylabel("Слово")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_width() + max(counts) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            str(count),
            va="center",
            fontsize=8,
        )
    plt.xlim(0, max(counts) * 1.12)
    plt.tight_layout()
    plt.savefig(figures_dir / "top_20_words.png")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2: Data ingestion & chunking pipeline")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_cfg = cfg["dataset"]
    ch_cfg = cfg["chunking"]

    raw_cache_path = Path("data/raw_arxiv.jsonl")
    chunks_path = Path("data/chunks.jsonl")
    report_dir = Path("data")
    sample_path = report_dir / "sample_10.txt"
    stats_path = report_dir / "stats.json"
    figures_dir = report_dir / "figures"

    t0 = time.time()

    raw_docs = fetch_arxiv_documents(
        base_url=ds_cfg["source"],
        category=ds_cfg["category"],
        date_from=ds_cfg["date_from"],
        date_to=ds_cfg["date_to"],
        max_documents=int(ds_cfg["max_documents"]),
        raw_cache_path=raw_cache_path,
        force_download=args.force_download,
    )

    cleaned_docs, duplicates_removed, filtered_short = clean_corpus(
        raw_docs=raw_docs,
        min_length_chars=int(ch_cfg["min_doc_length_chars"]),
    )

    chunks, overlap_tokens = chunk_corpus(
        cleaned_docs=cleaned_docs,
        chunk_size_tokens=int(ch_cfg["chunk_size_tokens"]),
        overlap_ratio=float(ch_cfg["chunk_overlap_ratio"]),
    )

    save_jsonl(chunks, chunks_path)
    save_random_sample(cleaned_docs, sample_path, n=10, seed=42)
    top_words = compute_top_words(cleaned_docs, top_n=20)
    generate_plots(chunks, top_words, figures_dir, int(ch_cfg["chunk_size_tokens"]))

    jsonl_bytes = chunks_path.stat().st_size
    elapsed = round(time.time() - t0, 2)

    stats = {
        "dataset": {
            "source": ds_cfg["source"],
            "category": ds_cfg["category"],
            "date_from": ds_cfg["date_from"],
            "date_to": ds_cfg["date_to"],
            "license": ds_cfg["license"],
        },
        "cleaning": {
            "raw_documents": len(raw_docs),
            "duplicates_removed": duplicates_removed,
            "filtered_short_documents": filtered_short,
            "min_doc_length_chars": int(ch_cfg["min_doc_length_chars"]),
            "cleaned_documents": len(cleaned_docs),
            "doc_chars": summarize_distribution([len(d["text"]) for d in cleaned_docs]),
            "doc_words": summarize_distribution([len(d["text"].split()) for d in cleaned_docs]),
        },
        "chunking": {
            "tokenizer": "tiktoken (cl100k_base)",
            "chunk_size_tokens": int(ch_cfg["chunk_size_tokens"]),
            "overlap_ratio": float(ch_cfg["chunk_overlap_ratio"]),
            "overlap_tokens": overlap_tokens,
            "total_chunks": len(chunks),
            "avg_chunks_per_doc": round(len(chunks) / max(1, len(cleaned_docs)), 2),
            "chunk_tokens": summarize_distribution([c["token_count"] for c in chunks]),
            "chunk_words": summarize_distribution([c["word_count"] for c in chunks]),
            "chunk_chars": summarize_distribution([c["char_count"] for c in chunks]),
        },
        "output": {
            "jsonl_path": str(chunks_path.as_posix()),
            "jsonl_size_bytes": jsonl_bytes,
            "jsonl_size_mb": round(jsonl_bytes / (1024 * 1024), 2),
            "elapsed_seconds": elapsed,
        },
        "top_20_words": top_words,
        "sample_chunks": chunks[:2],
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n=== ПІДСУМОК ПАЙПЛАЙНА ЛБ2 ===")
    print(f"Сирих документів:      {stats['cleaning']['raw_documents']}")
    print(f"Видалено дублікатів:   {stats['cleaning']['duplicates_removed']}")
    print(f"Відфільтровано <100:   {stats['cleaning']['filtered_short_documents']}")
    print(f"Очищених документів:   {stats['cleaning']['cleaned_documents']}")
    print(f"Згенеровано чанків:    {stats['chunking']['total_chunks']}")
    print(f"Середній чанк:         {stats['chunking']['chunk_tokens']['mean']} токенів "
          f"({stats['chunking']['chunk_words']['mean']} слів)")
    print(f"Розмір chunks.jsonl:   {stats['output']['jsonl_size_mb']} МБ")
    print(f"Час виконання:         {elapsed} с")
    print(f"Артефакти збережено у: data")


if __name__ == "__main__":
    main()