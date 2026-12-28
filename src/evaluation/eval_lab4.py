import json
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import yaml

from src.retrieval.hybrid_search import HybridSearcher


CONFIG_PATH = Path("config/config.yaml")

OUTPUT_DIR = Path("reports/lab-4")
FIGURES_DIR = OUTPUT_DIR / "figures"

REPEATS = 3
TOP_K = 10

SELECTED_QUERIES = [
    "eval_001",
    "eval_005",
    "eval_007",
    "eval_011",
    "eval_017",
]

COLORS = {
    "Dense": "#4878A8",
    "BM25": "#E58B43",
    "Hybrid RRF": "#4C9F70",
}


def load_queries(path):
    """Завантаження оцінювального набору."""

    with open(path, encoding="utf-8") as file:
        queries = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if len(queries) != 25:
        raise ValueError(
            f"Expected 25 queries, got {len(queries)}"
        )

    query_ids = {q["query_id"] for q in queries}

    if len(query_ids) != len(queries):
        raise ValueError("Duplicate query IDs detected.")

    if not set(SELECTED_QUERIES).issubset(query_ids):
        raise ValueError("Selected queries are missing.")

    return queries


def get_relevant_rank(results, relevant_id):
    """Визначення позиції еталонного чанка."""

    for rank, item in enumerate(results, start=1):
        if item["chunk_id"] == relevant_id:
            return rank

    return None


def calculate_metrics(records):
    """Обчислення метрик пошуку."""

    ranks = [record["rank"] for record in records]
    count = len(ranks)

    if count == 0:
        raise ValueError("No evaluation records.")

    def recall_at(k):
        return sum(
            rank is not None and rank <= k
            for rank in ranks
        ) / count

    mrr = sum(
        1 / rank if rank is not None else 0
        for rank in ranks
    ) / count

    times = [
        value
        for record in records
        for value in record["latencies_ms"]
    ]

    return {
        "queries": count,
        "recall_at_1": round(recall_at(1), 6),
        "recall_at_5": round(recall_at(5), 6),
        "recall_at_10": round(recall_at(10), 6),
        "mrr_at_10": round(mrr, 6),
        "mean_latency_ms": round(
            statistics.mean(times), 2
        ),
        "median_latency_ms": round(
            statistics.median(times), 2
        ),
    }


def validate_results(results):
    """Перевірка коректності пошукової видачі."""

    ids = [item["chunk_id"] for item in results]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunks detected.")

    if len(results) > TOP_K:
        raise ValueError("Unexpected result count.")

    for rank, item in enumerate(results, start=1):
        if item["rank"] != rank:
            raise ValueError("Incorrect ranking.")

        if not item["text"].strip():
            raise ValueError("Empty chunk text.")


def compact_results(results):
    """Збереження рангів, ідентифікаторів та оцінок."""

    fields = [
        "rank",
        "chunk_id",
        "title",
        "similarity",
        "bm25_score",
        "rrf_score",
        "dense_rank",
        "bm25_rank",
    ]

    return [
        {
            field: item[field]
            for field in fields
            if field in item
        }
        for item in results
    ]


def evaluate(queries, searcher):

    methods = {
        "Dense": lambda q: searcher.dense.search(
            query=q,
            top_k=TOP_K,
            use_prefix=searcher.use_prefix
        ),
        "BM25": lambda q: searcher.bm25.search(
            query=q,
            top_k=TOP_K
        ),
        "Hybrid RRF": lambda q: searcher.search(
            query=q,
            top_k=TOP_K
        ),
    }

    print("\nWARM-UP")

    warmup_query = (
        "Natural language processing "
        "and language model evaluation"
    )

    for name, method in methods.items():
        method(warmup_query)
        print(f"{name}: ready")

    records = {
        name: []
        for name in methods
    }

    names = list(methods)

    print("\nEVALUATION STARTED")
    print("=" * 75)

    for index, query in enumerate(queries):

        query_text = query["query"]
        relevant_id = query["relevant_chunk_id"]

        measurements = {
            name: []
            for name in methods
        }

        outputs = {}

        for repeat in range(REPEATS):

            # Чергування порядку запуску алгоритмів
            offset = (index + repeat) % len(names)

            order = names[offset:] + names[:offset]

            for name in order:

                start = time.perf_counter()

                results, _ = methods[name](query_text)

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                validate_results(results)

                measurements[name].append(
                    round(elapsed, 4)
                )

                ids = [
                    item["chunk_id"]
                    for item in results
                ]

                if name in outputs:
                    previous_ids = [
                        item["chunk_id"]
                        for item in outputs[name]
                    ]

                    if previous_ids != ids:
                        raise ValueError(
                            f"Unstable ranking: "
                            f"{query['query_id']} / {name}"
                        )
                else:
                    outputs[name] = results

        positions = {}

        for name in methods:

            results = outputs[name]

            rank = get_relevant_rank(
                results,
                relevant_id
            )

            positions[name] = (
                str(rank) if rank is not None else "-"
            )

            records[name].append({
                "query_id": query["query_id"],
                "query": query_text,
                "query_type": query["query_type"],
                "relevant_chunk_id": relevant_id,
                "rank": rank,
                "latencies_ms": measurements[name],
                "mean_latency_ms": round(
                    statistics.mean(measurements[name]), 2
                ),
                "results": compact_results(results),
            })

        print(
            f"[{index + 1:02d}/{len(queries)}] "
            f"{query['query_id']} | "
            f"Dense: {positions['Dense']:>2} | "
            f"BM25: {positions['BM25']:>2} | "
            f"RRF: {positions['Hybrid RRF']:>2}"
        )

    return records


def calculate_by_type(records):
    """Оцінювання за типами запитів."""

    output = {}

    for name, items in records.items():

        query_types = sorted({
            item["query_type"]
            for item in items
        })

        output[name] = {}

        for query_type in query_types:

            selected = [
                item for item in items
                if item["query_type"] == query_type
            ]

            output[name][query_type] = (
                calculate_metrics(selected)
            )

    return output


def build_comparison(records):
    """Формування таблиці п'яти запитів."""

    comparison = []

    for query_id in SELECTED_QUERIES:

        row = {"query_id": query_id}

        for name, items in records.items():

            record = next(
                item for item in items
                if item["query_id"] == query_id
            )

            row["query"] = record["query"]

            row["relevant_chunk_id"] = (
                record["relevant_chunk_id"]
            )

            row[name] = record["rank"]

        comparison.append(row)

    return comparison


def print_summary(summary):

    print("\nRETRIEVAL QUALITY")
    print("=" * 78)

    print(
        f"{'Method':<15}"
        f"{'R@1':>10}"
        f"{'R@5':>10}"
        f"{'R@10':>10}"
        f"{'MRR@10':>10}"
        f"{'Mean ms':>11}"
        f"{'Median ms':>12}"
    )

    print("-" * 78)

    for name, metrics in summary.items():

        print(
            f"{name:<15}"
            f"{metrics['recall_at_1']:>10.3f}"
            f"{metrics['recall_at_5']:>10.3f}"
            f"{metrics['recall_at_10']:>10.3f}"
            f"{metrics['mrr_at_10']:>10.3f}"
            f"{metrics['mean_latency_ms']:>11.2f}"
            f"{metrics['median_latency_ms']:>12.2f}"
        )

    print("=" * 78)


def print_comparison(comparison):

    print("\nSELECTED QUERY COMPARISON")
    print("=" * 65)

    print(
        f"{'Query ID':<15}"
        f"{'Dense':>12}"
        f"{'BM25':>12}"
        f"{'Hybrid RRF':>16}"
    )

    print("-" * 65)

    for row in comparison:

        print(
            f"{row['query_id']:<15}"
            f"{str(row['Dense'] or '-'):>12}"
            f"{str(row['BM25'] or '-'):>12}"
            f"{str(row['Hybrid RRF'] or '-'):>16}"
        )

    print("=" * 65)


def plot_quality(summary):

    metrics = [
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "mrr_at_10",
    ]

    labels = [
        "Recall@1",
        "Recall@5",
        "Recall@10",
        "MRR@10",
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    width = 0.24
    positions = list(range(len(metrics)))

    for index, (name, values) in enumerate(
        summary.items()
    ):

        scores = [
            values[metric] * 100
            for metric in metrics
        ]

        x = [
            p + (index - 1) * width
            for p in positions
        ]

        bars = ax.bar(
            x,
            scores,
            width=width,
            label=name,
            color=COLORS[name],
        )

        ax.bar_label(
            bars,
            labels=[
                f"{score:.1f}"
                for score in scores
            ],
            padding=3,
            fontsize=9
        )

    ax.set_xticks(positions, labels)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Значення метрики, %")
    ax.set_title(
        "Порівняння якості алгоритмів пошуку",
        pad=15
    )

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
        frameon=False
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "retrieval_quality.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_latency(summary):

    names = list(summary)

    mean_values = [
        summary[name]["mean_latency_ms"]
        for name in names
    ]

    median_values = [
        summary[name]["median_latency_ms"]
        for name in names
    ]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    positions = list(range(len(names)))
    width = 0.32

    mean_bars = ax.bar(
        [p - width / 2 for p in positions],
        mean_values,
        width,
        label="Середній час",
        color="#4878A8"
    )

    median_bars = ax.bar(
        [p + width / 2 for p in positions],
        median_values,
        width,
        label="Медіанний час",
        color="#4C9F70"
    )

    ax.bar_label(
        mean_bars,
        fmt="%.2f",
        padding=3,
        fontsize=10
    )

    ax.bar_label(
        median_bars,
        fmt="%.2f",
        padding=3,
        fontsize=10
    )

    ax.set_xticks(positions, names)
    ax.set_ylabel("Час пошуку, мс")

    ax.set_title(
        "Порівняння часу виконання пошукових запитів",
        pad=15
    )

    ax.set_ylim(
        0,
        max(mean_values + median_values) * 1.25
    )

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "retrieval_latency.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_PATH, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    queries = load_queries(
        config["evaluation"]["eval_set_path"]
    )

    print("=" * 75)
    print("LAB 4: RETRIEVAL EVALUATION")
    print("=" * 75)
    print(f"Queries: {len(queries)}")
    print(f"Top-K: {TOP_K}")
    print(f"Timing repetitions: {REPEATS}")

    print("\nInitializing search engines...")

    searcher = HybridSearcher(CONFIG_PATH)

    # Перевірка відповідності корпусів
    bm25_ids = {
        item["chunk_id"]
        for item in searcher.bm25.chunks
    }

    dense_ids = set(
        searcher.dense.collection.get(
            include=[]
        )["ids"]
    )

    if dense_ids != bm25_ids:
        raise ValueError(
            "Dense and BM25 corpora do not match."
        )

    if len(bm25_ids) != 4120:
        raise ValueError(
            "Unexpected corpus size."
        )

    for query in queries:
        if query["relevant_chunk_id"] not in bm25_ids:
            raise ValueError(
                f"Missing target: {query['query_id']}"
            )

    print(f"Corpus size: {len(bm25_ids)}")
    print("Corpus consistency: PASSED")

    records = evaluate(queries, searcher)

    summary = {
        name: calculate_metrics(items)
        for name, items in records.items()
    }

    by_type = calculate_by_type(records)

    comparison = build_comparison(records)

    print_summary(summary)
    print_comparison(comparison)

    output = {
        "configuration": {
            "queries": len(queries),
            "corpus_size": len(bm25_ids),
            "top_k": TOP_K,
            "timing_repeats": REPEATS,
            "retrieval": config["retrieval"],
        },
        "summary": summary,
        "by_query_type": by_type,
        "selected_queries": comparison,
        "details": records,
    }

    results_path = OUTPUT_DIR / "retrieval_results.json"

    with open(
        results_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2
        )

    plot_quality(summary)
    plot_latency(summary)

    print("\nFILES SAVED:")
    print(results_path)
    print(FIGURES_DIR / "retrieval_quality.png")
    print(FIGURES_DIR / "retrieval_latency.png")

    print("\nEVALUATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()