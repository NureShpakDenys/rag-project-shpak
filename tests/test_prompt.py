from src.generation.prompt import (
    build_prompt,
    SYSTEM_INSTRUCTION,
    REFUSAL_MESSAGE
)

from src.retrieval.hybrid_search import HybridSearcher


def test_prompt():

    query = (
        "What risks arise when injecting new factual knowledge "
        "into pretrained language models through low-rank adapters?"
    )

    searcher = HybridSearcher()

    chunks, latency = searcher.search(
        query=query,
        top_k=5
    )

    prompt, sources = build_prompt(
        query=query,
        chunks=chunks,
        top_k=5
    )

    assert len(sources) == 5

    assert list(sources.keys()) == [1, 2, 3, 4, 5]

    assert query in prompt

    assert REFUSAL_MESSAGE in SYSTEM_INSTRUCTION

    assert len({
        source["chunk_id"]
        for source in sources.values()
    }) == 5

    for number, chunk in enumerate(chunks, start=1):

        assert f"SOURCE [{number}]" in prompt

        assert chunk["text"].strip() in prompt

        assert (
            sources[number]["chunk_id"]
            == chunk["chunk_id"]
        )

    try:
        build_prompt("", chunks)
    except ValueError:
        pass
    else:
        raise AssertionError("Empty query accepted.")

    try:
        build_prompt(query, chunks[:2])
    except ValueError:
        pass
    else:
        raise AssertionError("Insufficient context accepted.")

    try:
        build_prompt(
            query,
            [chunks[0], chunks[0], chunks[1]]
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate chunks accepted.")

    print("=" * 70)
    print("PROMPT CONSTRUCTION VALIDATION")
    print("=" * 70)

    print("Sources:", len(sources))
    print("Prompt length:", len(prompt), "characters")
    print("Retrieval latency:", latency, "ms")

    print("-" * 70)

    for number, source in sources.items():
        print(
            f"[{number}] {source['chunk_id']}"
        )

    print("-" * 70)
    print("Source numbering: PASSED")
    print("Source mapping: PASSED")
    print("Full context inclusion: PASSED")
    print("Refusal instruction: PASSED")
    print("Empty query handling: PASSED")
    print("Insufficient context handling: PASSED")
    print("Duplicate detection: PASSED")
    print("=" * 70)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    test_prompt()