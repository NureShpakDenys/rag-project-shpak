from src.embeddings.search import DenseSearcher


def test_dense_retrieval():
    searcher = DenseSearcher()

    query = (
        "What risks arise when injecting new factual knowledge "
        "into pretrained language models through low-rank adapters?"
    )

    results, latency = searcher.search(
        query=query,
        top_k=5,
        use_prefix=True
    )

    expected = "2502.14502v3::chunk_000"

    # Перевірка кількості результатів
    assert len(results) == 5

    # Перевірка унікальності фрагментів
    assert len({r["chunk_id"] for r in results}) == 5

    # Перевірка наявності повного тексту
    assert all(r["text"].strip() for r in results)

    # Перевірка нумерації результатів
    assert all(
        r["rank"] == i
        for i, r in enumerate(results, 1)
    )

    # Перевірка сортування за відстанню
    assert all(
        results[i]["distance"] <= results[i + 1]["distance"]
        for i in range(len(results) - 1)
    )

    # Перевірка релевантності першого результату
    assert results[0]["chunk_id"] == expected

    print("=" * 60)
    print("DENSE RETRIEVAL VALIDATION")
    print("=" * 60)
    print("Results:", len(results))
    print("Unique chunks:", len({r["chunk_id"] for r in results}))
    print("Top-1 ID:", results[0]["chunk_id"])
    print("Similarity:", results[0]["similarity"])
    print("Full text length:", len(results[0]["text"]))
    print("Snippet length:", len(results[0]["snippet"]))
    print("Latency:", latency, "ms")
    print("Expected top-1:", results[0]["chunk_id"] == expected)
    print("=" * 60)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    test_dense_retrieval()