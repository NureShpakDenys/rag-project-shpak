# ArXiv-CL Research Assistant

CLI RAG-система для пошуку й узагальнення наукових публікацій arXiv у категорії `cs.CL` за перший квартал 2025 року, період 01.01.2025 - 31.03.2025.

Автори, бригада ІПЗм-26-2, ХНУРЕ:
- Шпак Денис Олександрович, GitHub `NureShpakDenys`;
- Супрун Дарина Андріївна, GitHub `NureSuprunDaryna`.

## Технологічний стек

- мова програмування Python 3.11+;
- збір і підготовка даних: `requests`, `beautifulsoup4`, `tiktoken` з кодуванням `cl100k_base`, `pyyaml`, `matplotlib`;
- ембединги: `BAAI/bge-small-en-v1.5` через `sentence-transformers>=3.0.0`, розмірність 384;
- векторне сховище: Chroma через `chromadb>=0.5.0`, граф HNSW із метрикою `cosine`;
- лексичний пошук для етапу ЛБ4: `rank-bm25>=0.2.2`;
- генерація для етапу ЛБ4: `Gemini 3.1 Flash-Lite` через Google AI Studio API та `google-genai>=1.0.0`.

## Структура проєкту

```text
config/config.yaml                   # централізована конфігурація, версія 0.3.0-lab3
data/chunks.jsonl                    # 4 120 очищених чанків із 3 000 анотацій cs.CL
data/chroma_db/                      # локальний векторний індекс Chroma, 48,36 МБ
data/index_stats.json                # статистика векторного індексу ЛБ3
src/ingestion/pipeline.py            # конвеєр завантаження, очищення та чанкування ЛБ2
src/embeddings/build_index.py        # побудова векторного індексу Chroma ЛБ3
src/embeddings/search.py             # CLI-пошук top-K найближчих чанків ЛБ3
src/evaluation/validate_eval_set.py  # валідація оцінювального набору ЛБ3
src/evaluation/eval_retrieval.py     # вимірювання Recall@5, Recall@10, MRR@10 та графіки ЛБ3
tests/eval-set.jsonl                 # 25 пар запитів і релевантних чанків ЛБ3
reports/lab-1/                       # артефакти ЛБ1
reports/lab-2/                       # data-card.md, графіки та звіт ЛБ2
reports/lab-3/                       # report.md, eval_results.json та графіки ЛБ3
```

## Встановлення

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Запуск етапів

Збір та підготовка даних ЛБ2:

```powershell
python src/ingestion/pipeline.py
```

Побудова векторного індексу Chroma ЛБ3:

```powershell
python src/embeddings/build_index.py
```

CLI-пошук top-5 ЛБ3:

```powershell
python src/embeddings/search.py --query "How can perplexity be used to prune unnecessary steps in Chain-of-Thought reasoning?"
```

Валідація та оцінювання якості пошуку ЛБ3:

```powershell
python src/evaluation/validate_eval_set.py
python src/evaluation/eval_retrieval.py
```

## Релізи

- `lab-1` - проєктування RAG-системи;
- `lab-2` - збір, очищення та чанкування даних;
- `lab-3` - векторні представлення даних та індекс Chroma.
