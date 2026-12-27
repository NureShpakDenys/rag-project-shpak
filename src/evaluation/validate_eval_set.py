"""Validation script for tests/eval-set.jsonl against data/chunks.jsonl."""

from collections import Counter
import json
from pathlib import Path
import sys
import yaml

REQUIRED_FIELDS = ("query_id", "query", "relevant_chunk_id", "arxiv_id", "query_type")
ALLOWED_TYPES = {"terminological", "conceptual_paraphrase", "method_benchmark"}


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def load_chunks_index(chunks_path: Path) -> dict[str, dict]:
    index: dict[str, dict] = {}
    with chunks_path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            index[record["chunk_id"]] = record
    return index


def validate_eval_set(eval_path: Path, chunks_index: dict[str, dict]) -> list[str]:
    errors: list[str] = []
    if not eval_path.exists():
        return [f"Файл оцінювального набору не знайдено: {eval_path}"]

    records: list[dict] = []
    with eval_path.open("r", encoding="utf-8-sig") as f:
        for line_num, raw_line in enumerate(f, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                errors.append(f"Рядок {line_num}: некоректний JSON ({exc})")
                continue
            records.append(item)

    if not (15 <= len(records) <= 25):
        errors.append(f"Кількість записів ({len(records)}) виходить за межі 15..25")

    seen_ids: set[str] = set()
    seen_queries: set[str] = set()
    seen_chunks: set[str] = set()
    type_counts: Counter[str] = Counter()
    chunk_idx_counts: Counter[int] = Counter()

    for idx, item in enumerate(records, start=1):
        for field in REQUIRED_FIELDS:
            if not isinstance(item.get(field), str) or not item[field].strip():
                errors.append(f"Запис #{idx}: відсутнє або порожнє поле '{field}'")

        qid = item.get("query_id", "")
        query = item.get("query", "")
        cid = item.get("relevant_chunk_id", "")
        arxiv_id = item.get("arxiv_id", "")
        qtype = item.get("query_type", "")

        if qid in seen_ids:
            errors.append(f"Дубль query_id: {qid}")
        seen_ids.add(qid)

        if query.lower() in seen_queries:
            errors.append(f"Дубль тексту запиту: {qid}")
        seen_queries.add(query.lower())

        if cid in seen_chunks:
            errors.append(f"Дубль relevant_chunk_id: {cid}")
        seen_chunks.add(cid)

        if qtype not in ALLOWED_TYPES:
            errors.append(f"Невідомий query_type у {qid}: {qtype}")
        else:
            type_counts[qtype] += 1

        chunk = chunks_index.get(cid)
        if chunk is None:
            errors.append(f"{qid}: chunk_id '{cid}' відсутній у data/chunks.jsonl")
        else:
            if chunk.get("arxiv_id") != arxiv_id:
                errors.append(
                    f"{qid}: невідповідність arxiv_id ({arxiv_id} != {chunk.get('arxiv_id')})"
                )
            chunk_idx_counts[int(chunk.get("chunk_index", -1))] += 1

    if not errors:
        print("=== ВАЛІДАЦІЯ ОЦІНЮВАЛЬНОГО НАБОРУ ПРОЙДЕНА ===")
        print(f"Файл набору:          {eval_path}")
        print(f"Всього запитів:       {len(records)}")
        print(f"Унікальних чанків:    {len(seen_chunks)} / {len(chunks_index)}")
        print("Розподіл за типом запиту:")
        for qtype, count in sorted(type_counts.items()):
            print(f"  - {qtype:<22}: {count}")
        print("Розподіл за позицією чанка в статті:")
        for cidx, count in sorted(chunk_idx_counts.items()):
            print(f"  - chunk_{cidx:03d}              : {count}")

    return errors


def main() -> int:
    cfg = load_config(Path("config/config.yaml"))
    chunks_path = Path(cfg["vector_store"]["chunks_path"])
    eval_path = Path(cfg["evaluation"]["eval_set_path"])

    chunks_index = load_chunks_index(chunks_path)
    errors = validate_eval_set(eval_path, chunks_index)

    if errors:
        print("=== ПОМИЛКИ ВАЛІДАЦІЇ ===", file=sys.stderr)
        for err in errors:
            print(f" - {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
