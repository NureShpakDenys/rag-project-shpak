"""Build the extended gold evaluation dataset for Laboratory 5."""

import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVAL_SET_PATH = PROJECT_ROOT / "tests" / "eval-set.jsonl"
GOLD_SET_PATH = PROJECT_ROOT / "tests" / "gold-set.jsonl"
CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks.jsonl"

REFUSAL_MESSAGE = "Insufficient information in the provided sources."


# Reference answers for the original evaluation dataset.
REFERENCE_ANSWERS = {
    "eval_001": (
        "In non-adversarial Subtask A, the weighted ensemble scored "
        "0.826 aggregate TPR and ranked 10th of 23. In adversarial "
        "Subtask B, fine-tuned RoBERTa-base scored 0.801 TPR and "
        "ranked 8th of 22."
    ),

    "eval_002": (
        "PLDR-LLM computes the nearly invariant energy-curvature "
        "tensor once and reuses it from the G-cache in place of "
        "the network that generates it in power law graph attention. "
        "The authors report unchanged zero-shot scores."
    ),

    "eval_003": (
        "The agent explicitly considers viable solutions and uses "
        "Bayesian experimental design to select clarifying questions "
        "that maximize expected information gain about the intended "
        "task."
    ),

    "eval_004": (
        "MADP models interactions between CBT elements such as "
        "emotion and cognition. Multiple agents use these relationships "
        "to interpret the seeker's circumstances and tailor a "
        "one-turn response."
    ),

    "eval_005": (
        "LoRA updates can reduce external QA performance even when "
        "training mixes known and new facts. Entity imbalance can "
        "favor a few frequent answers, while increased confidence "
        "makes refusals rare."
    ),

    "eval_006": (
        "Gumbel-Softmax provides a differentiable approximation to "
        "discrete token selection during GAN training. Generated "
        "samples augment real data for subsequent Transformer "
        "fine-tuning."
    ),

    "eval_007": (
        "The Open Floor Protocol carries each reviewer's hallucination "
        "assessment and reasons in structured JSON. A fourth-level "
        "evaluator assesses the Total Hallucination Score, which "
        "fell by 0.131 per prompt on average across 310 prompts."
    ),

    "eval_008": (
        "Synthetic users simulate varied multi-turn interactions "
        "to test extraction, context awareness and adaptation. "
        "In loan applications, adaptive strategies improved extraction "
        "accuracy, especially for ambiguous replies."
    ),

    "eval_009": (
        "Models can shift between distributed representations and "
        "near-discrete encodings of morphosyntactic knowledge, "
        "with intermediate behavior depending on the task."
    ),

    "eval_010": (
        "Screenshots help GPT-4o interpret surrounding components "
        "and select suitable contrast colors. Simple WCAG issues "
        "are easier to fix, while complex ones still require human "
        "review and iteration."
    ),

    "eval_011": (
        "Remove a step and measure the increase in perplexity. "
        "Retain steps whose removal causes a large increase, "
        "then use shorter demonstrations or fine-tuning examples "
        "to reduce reasoning effort."
    ),

    "eval_012": (
        "Images can help vision-language models interpret cultural "
        "values, but alignment varies considerably across contexts. "
        "Visual inputs alone are therefore an unreliable general "
        "proxy."
    ),

    "eval_013": (
        "Lightweight debiasing can narrow dialectal disparities "
        "in RoBERTa hate speech detection, but effectiveness depends "
        "heavily on training set construction and attention to "
        "representation bias."
    ),

    "eval_014": (
        "HMG-Emo uses heterogeneous graph learning with deep features "
        "and a dynamic context fusion module that adaptively combines "
        "social media modalities for personalized emotion recognition."
    ),

    "eval_015": (
        "Community notes cited fact-checkers up to five times more "
        "often than previously reported. Notes on broader narratives "
        "were twice as likely to reference fact-checking sources "
        "as other sources."
    ),

    "eval_016": (
        "Simple fusion improved F1 by 9.9 percentage points on "
        "HateMM videos but struggled with subtle image-text "
        "interactions and benign confounders in Hateful Memes."
    ),

    "eval_017": (
        "Yes. Models can help examiners assess claim novelty by "
        "explaining how claims correspond to cited prior art, "
        "although current accuracy limits their use for independent "
        "decisions."
    ),

    "eval_018": (
        "SensitiveQA contains about 57,000 Chinese and English "
        "open-ended QA interactions involving sensitive information. "
        "PRIV-QA uses multiple stages to protect user information "
        "proactively while preserving cloud model response quality."
    ),

    "eval_019": (
        "Without exact keyword matches, attention has more difficulty "
        "locating relevant information as context grows. Even GPT-4o "
        "dropped from 99.3% to 69.7%, and reasoning or CoT prompting "
        "did not eliminate the problem."
    ),

    "eval_020": (
        "Bi-LSTM consistently outperformed the other deep learning "
        "and language model architectures across datasets. Random "
        "Forest led the conventional machine learning models."
    ),

    "eval_021": (
        "Adapt-Pruner reported average commonsense accuracy gains "
        "of 1% to 7% over competing pruning methods and recovered "
        "MobileLLM performance on MMLU for 125M to 600M models "
        "with 200 times fewer tokens."
    ),

    "eval_022": (
        "Updating GREATER-A and GREATER-D together helps the defense "
        "generalize across attack types and intensities. Across ten "
        "perturbation strategies and six attacks, GREATER-D reduced "
        "ASR by 0.67% relative to leading defenses."
    ),

    "eval_023": (
        "IntellAgent represents policy interactions in a graph "
        "that captures relationships, likelihoods and complexity. "
        "This helps pinpoint performance gaps and target improvements."
    ),

    "eval_024": (
        "Tips preserve general lessons from prior tasks, while "
        "Shortcuts store executable subroutines for reuse. "
        "Mobile-Agent-E reported a 22% absolute improvement over "
        "prior approaches across three model backbones on "
        "Mobile-Eval-E."
    ),

    "eval_025": (
        "On CodeElo, o1-mini achieved an Elo rating of 1578 and "
        "QwQ-32B-Preview achieved 1261."
    ),
}


# Complex queries requiring evidence from multiple chunks.
COMPLEX_QUERIES = [
    {
        "query_id": "eval_026",
        "query": (
            "How could active task disambiguation guide an assistant "
            "facing ambiguous loan application answers, and how could "
            "synthetic users test whether it helps?"
        ),
        "expected_answer": (
            "Select clarification questions that maximize information "
            "gain over plausible interpretations. Simulate ambiguous "
            "loan applicant replies and compare extraction accuracy "
            "across strategies. The loan study found adaptive strategies "
            "particularly helpful for ambiguous replies."
        ),
        "source_queries": ["eval_003", "eval_008"],
    },

    {
        "query_id": "eval_027",
        "query": (
            "What work do PLDR-LLM G-caching and perplexity-based "
            "critical CoT step selection each avoid at inference?"
        ),
        "expected_answer": (
            "G-caching avoids repeatedly computing a nearly invariant "
            "energy-curvature tensor. Critical-step selection instead "
            "reduces generated reasoning by retaining steps whose "
            "removal substantially increases perplexity."
        ),
        "source_queries": ["eval_002", "eval_011"],
    },

    {
        "query_id": "eval_028",
        "query": (
            "How do screenshots help GPT-4o fix WCAG issues, and why "
            "should this success not be generalized to visual assessment "
            "of cultural alignment?"
        ),
        "expected_answer": (
            "Screenshots expose nearby elements that guide decisions "
            "such as contrast selection. Cultural alignment varies "
            "across contexts even with images, so success on these "
            "concrete visual cues does not establish reliable cultural "
            "alignment."
        ),
        "source_queries": ["eval_010", "eval_012"],
    },

    {
        "query_id": "eval_029",
        "query": (
            "How does HMG-Emo combine modalities, and what contrast "
            "between HateMM and Hateful Memes illustrates the limits "
            "of simple embedding fusion?"
        ),
        "expected_answer": (
            "HMG-Emo adapts modality integration through dynamic "
            "context fusion in a heterogeneous graph. Simple fusion "
            "gained 9.9 F1 percentage points on HateMM but missed "
            "subtle image-text interactions in memes."
        ),
        "source_queries": ["eval_014", "eval_016"],
    },

    {
        "query_id": "eval_030",
        "query": (
            "Which risks does PRIV-QA address in cloud interactions, "
            "and which separate risks should be monitored after LoRA "
            "factual updates?"
        ),
        "expected_answer": (
            "PRIV-QA protects sensitive personal information during "
            "cloud interactions. After LoRA updates, monitor external "
            "QA accuracy, bias toward overrepresented answers and "
            "excessive confidence with fewer refusals."
        ),
        "source_queries": ["eval_005", "eval_018"],
    },

    {
        "query_id": "eval_031",
        "query": (
            "How do IntellAgent policy graphs and Mobile-Agent-E Tips "
            "and Shortcuts serve different purposes in improving agents?"
        ),
        "expected_answer": (
            "IntellAgent models policy relationships, likelihoods "
            "and complexity to diagnose performance gaps. "
            "Mobile-Agent-E stores lessons as Tips and reusable "
            "executable routines as Shortcuts to improve subsequent "
            "task execution."
        ),
        "source_queries": ["eval_023", "eval_024"],
    },
]


# Out-of-domain queries requiring a refusal.
NEGATIVE_QUERIES = [
    {
        "query_id": "eval_032",
        "query": (
            "What were the exact ticket prices for the 2026 "
            "Salzburg Festival opening concert?"
        ),
    },

    {
        "query_id": "eval_033",
        "query": (
            "What is the winter 2026 timetable for bus line A "
            "in Nordhausen?"
        ),
    },

    {
        "query_id": "eval_034",
        "query": (
            "How many grams of butter does my grandmother use "
            "in her handwritten apple pie recipe?"
        ),
    },

    {
        "query_id": "eval_035",
        "query": (
            "Which table did I reserve for dinner in Warsaw "
            "on 31 December 2026?"
        ),
    },
]


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL records from a file."""

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    records = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {path}"
                ) from exc

    return records


def build_standard_queries(
    original_records: list[dict],
) -> list[dict]:
    """Extend original queries with reference answers."""

    records = []

    for item in original_records:
        query_id = item["query_id"]

        if query_id not in REFERENCE_ANSWERS:
            raise ValueError(
                f"Missing reference answer for {query_id}"
            )

        record = {
            "query_id": query_id,
            "query": item["query"],
            "expected_answer": REFERENCE_ANSWERS[query_id],
            "query_type": item["query_type"],
            "difficulty": "standard",
            "relevant_chunk_ids": [
                item["relevant_chunk_id"]
            ],
            "arxiv_ids": [
                item["arxiv_id"]
            ],
            "expected_refusal": False,
        }

        records.append(record)

    return records


def build_complex_queries(
    original_index: dict[str, dict],
) -> list[dict]:
    """Create queries requiring information from multiple sources."""

    records = []

    for item in COMPLEX_QUERIES:
        source_records = [
            original_index[query_id]
            for query_id in item["source_queries"]
        ]

        chunk_ids = [
            source["relevant_chunk_id"]
            for source in source_records
        ]

        arxiv_ids = [
            source["arxiv_id"]
            for source in source_records
        ]

        if len(set(chunk_ids)) < 2:
            raise ValueError(
                f"{item['query_id']} requires multiple unique chunks."
            )

        record = {
            "query_id": item["query_id"],
            "query": item["query"],
            "expected_answer": item["expected_answer"],
            "query_type": "multi_source_synthesis",
            "difficulty": "complex",
            "relevant_chunk_ids": chunk_ids,
            "arxiv_ids": arxiv_ids,
            "expected_refusal": False,
        }

        records.append(record)

    return records


def build_negative_queries() -> list[dict]:
    """Create out-of-domain queries with expected refusals."""

    records = []

    for item in NEGATIVE_QUERIES:
        record = {
            "query_id": item["query_id"],
            "query": item["query"],
            "expected_answer": REFUSAL_MESSAGE,
            "query_type": "out_of_domain",
            "difficulty": "negative",
            "relevant_chunk_ids": [],
            "arxiv_ids": [],
            "expected_refusal": True,
        }

        records.append(record)

    return records


def check_chunk_references(
    records: list[dict],
    chunks: list[dict],
) -> None:
    """Check that all referenced chunks exist in the corpus."""

    chunks_index = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    for record in records:
        chunk_ids = record["relevant_chunk_ids"]
        arxiv_ids = record["arxiv_ids"]

        if len(chunk_ids) != len(arxiv_ids):
            raise ValueError(
                f"Inconsistent references in {record['query_id']}"
            )

        for chunk_id, arxiv_id in zip(chunk_ids, arxiv_ids):
            if chunk_id not in chunks_index:
                raise ValueError(
                    f"Unknown chunk: {chunk_id}"
                )

            if chunks_index[chunk_id]["arxiv_id"] != arxiv_id:
                raise ValueError(
                    f"Incorrect article reference: {chunk_id}"
                )


def save_jsonl(
    records: list[dict],
    output_path: Path,
) -> None:
    """Save records in UTF-8 JSONL format."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def print_summary(
    records: list[dict],
    corpus_size: int,
) -> None:
    """Print dataset statistics."""

    difficulty_counts = Counter(
        record["difficulty"]
        for record in records
    )

    type_counts = Counter(
        record["query_type"]
        for record in records
    )

    unique_chunks = {
        chunk_id
        for record in records
        for chunk_id in record["relevant_chunk_ids"]
    }

    print("=" * 60)
    print("GOLD EVALUATION DATASET - LABORATORY 5")
    print("=" * 60)

    print(f"Corpus size:             {corpus_size}")
    print(f"Total queries:           {len(records)}")
    print(f"Unique relevant chunks:  {len(unique_chunks)}")

    print("-" * 60)
    print("QUERY DISTRIBUTION BY DIFFICULTY")
    print("-" * 60)

    for difficulty in ("standard", "complex", "negative"):
        count = difficulty_counts[difficulty]
        percentage = count / len(records) * 100

        print(
            f"{difficulty:<30} "
            f"{count:>3} "
            f"({percentage:>5.1f}%)"
        )

    print("-" * 60)
    print("QUERY DISTRIBUTION BY TYPE")
    print("-" * 60)

    for query_type, count in sorted(type_counts.items()):
        print(f"{query_type:<30} {count:>3}")

    print("-" * 60)

    print("Reference answers:       OK")
    print("Chunk references:        OK")
    print("Output:                  tests/gold-set.jsonl")

    print("=" * 60)
    print("GOLD DATASET CREATED SUCCESSFULLY")
    print("=" * 60)


def main() -> int:
    """Build and save the complete gold evaluation dataset."""

    original_records = load_jsonl(EVAL_SET_PATH)
    chunks = load_jsonl(CHUNKS_PATH)

    if len(original_records) != 25:
        raise ValueError(
            f"Expected 25 original queries, "
            f"got {len(original_records)}."
        )

    original_index = {
        record["query_id"]: record
        for record in original_records
    }

    if set(original_index) != set(REFERENCE_ANSWERS):
        raise ValueError(
            "Original query IDs do not match reference answers."
        )

    standard_records = build_standard_queries(
        original_records
    )

    complex_records = build_complex_queries(
        original_index
    )

    negative_records = build_negative_queries()

    gold_records = (
        standard_records
        + complex_records
        + negative_records
    )

    query_ids = [
        record["query_id"]
        for record in gold_records
    ]

    queries = [
        record["query"].strip().casefold()
        for record in gold_records
    ]

    if len(gold_records) != 35:
        raise ValueError(
            "The gold dataset must contain 35 queries."
        )

    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate query IDs detected.")

    if len(queries) != len(set(queries)):
        raise ValueError("Duplicate queries detected.")

    if any(
        not record["expected_answer"].strip()
        for record in gold_records
    ):
        raise ValueError("Empty reference answer detected.")

    check_chunk_references(
        gold_records,
        chunks,
    )

    save_jsonl(
        gold_records,
        GOLD_SET_PATH,
    )

    print_summary(
        gold_records,
        len(chunks),
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())