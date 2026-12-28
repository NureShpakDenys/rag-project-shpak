from math import isclose

from src.retrieval.hybrid_search import (
    reciprocal_rank_fusion
)


def make_chunk(chunk_id):
    return {
        "chunk_id": chunk_id,
        "arxiv_id": chunk_id,
        "title": chunk_id,
        "published": "",
        "text": "Test",
        "snippet": "Test"
    }


def test_rrf():

    dense = [
        make_chunk("A"),
        make_chunk("B"),
        make_chunk("C")
    ]

    bm25 = [
        make_chunk("C"),
        make_chunk("D"),
        make_chunk("A")
    ]

    results = reciprocal_rank_fusion(
        dense,
        bm25,
        k=60,
        top_k=4
    )

    scores = {
        item["chunk_id"]: item["rrf_score"]
        for item in results
    }

    assert len(results) == 4

    assert len(scores) == 4

    assert isclose(
        scores["A"],
        1 / 61 + 1 / 63,
        abs_tol=1e-8
    )

    assert isclose(
        scores["C"],
        1 / 63 + 1 / 61,
        abs_tol=1e-8
    )

    assert isclose(
        scores["B"],
        1 / 62,
        abs_tol=1e-8
    )

    assert isclose(
        scores["D"],
        1 / 62,
        abs_tol=1e-8
    )

    assert [
        item["chunk_id"] for item in results
    ] == ["A", "C", "B", "D"]

    assert len(
        reciprocal_rank_fusion(
            dense, bm25, top_k=2
        )
    ) == 2

    assert reciprocal_rank_fusion([], []) == []

    assert len(
        reciprocal_rank_fusion(dense, [])
    ) == 3

    print("=" * 60)
    print("RRF VALIDATION")
    print("=" * 60)

    for item in results:
        print(
            f"Chunk: {item['chunk_id']} | "
            f"Score: {item['rrf_score']:.8f}"
        )

    print("Formula calculation: PASSED")
    print("Unique chunks: PASSED")
    print("Ranking: PASSED")
    print("Top-K selection: PASSED")
    print("Empty results: PASSED")
    print("Single retriever: PASSED")
    print("=" * 60)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    test_rrf()