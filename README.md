# ArXiv-CL Research Assistant

CLI RAG-система для пошуку й узагальнення наукових публікацій arXiv у категорії `cs.CL` за перший квартал 2025 року, період 01.01.2025–31.03.2025.

Система приймає запити англійською мовою, виконує пошук релевантних фрагментів наукових публікацій, формує відповідь із цитуванням джерел та перевіряє коректність посилань. За недостатності інформації передбачено стандартну відмову від відповіді.

Автори, бригада ІПЗм-26-2, ХНУРЕ:

- Шпак Денис Олександрович, GitHub `NureShpakDenys`;
- Супрун Дарина Андріївна, GitHub `NureSuprunDaryna`.

## Технологічний стек

| Компонент | Технологія |
|---|---|
| Мова програмування | Python 3.11+ |
| Збір даних | requests, beautifulsoup4 |
| Токенізація корпусу | tiktoken, cl100k_base |
| Конфігурація | PyYAML |
| Модель ембедингів | BAAI/bge-small-en-v1.5 |
| Розмірність векторів | 384 |
| Векторне сховище | Chroma, HNSW, cosine |
| Щільний пошук | sentence-transformers |
| Розріджений пошук | rank-bm25 |
| Гібридний пошук | Reciprocal Rank Fusion |
| Генерація відповідей | Gemini 3.1 Flash-Lite |
| Взаємодія з API | google-genai |
| Змінні середовища | python-dotenv |
| Тестування | unittest |
| Візуалізація | Matplotlib |

## Архітектура системи

Обробка запиту складається з таких етапів:

1. Приймання запиту користувача через CLI.
2. Виконання щільного пошуку у векторному індексі Chroma.
3. Виконання розрідженого пошуку BM25.
4. Об'єднання результатів за алгоритмом RRF.
5. Формування контексту з п'яти найкращих фрагментів.
6. Генерація відповіді мовною моделлю Gemini.
7. Перевірка цитувань та повторна генерація за необхідності.
8. Виведення результату в консоль або збереження у JSON.

## Структура проєкту

```text
config/
    config.yaml                  # Централізована конфігурація

data/
    chunks.jsonl                 # Підготовлений корпус чанків
    chroma_db/                   # Векторний індекс Chroma
    index_stats.json             # Статистика індексу

src/
    ingestion/
        pipeline.py              # Збір, очищення та розбиття даних

    embeddings/
        build_index.py           # Побудова векторного індексу
        search.py                # Щільний пошук

    retrieval/
        bm25_search.py           # Розріджений пошук BM25
        hybrid_search.py         # Гібридний пошук RRF

    generation/
        prompt.py                # Формування промпта
        generator.py             # Генерація відповідей Gemini
        validator.py             # Перевірка цитувань

    evaluation/
        validate_eval_set.py     # Валідація оцінювального набору
        eval_retrieval.py        # Експерименти ЛБ3
        eval_lab4.py             # Порівняння алгоритмів пошуку
        eval_generation.py       # Наскрізне тестування RAG

    rag_cli.py                   # Єдиний CLI-інтерфейс

tests/
    eval-set.jsonl               # 25 контрольних запитів
    test_dense.py                # Перевірка щільного пошуку
    test_rrf.py                  # Перевірка алгоритму RRF
    test_prompt.py               # Перевірка формування промпта
    test_validator.py            # Модульні тести валідатора
    check_generation.py          # Перевірка генерації

reports/
    lab-1/                       # Артефакти ЛБ1
    lab-2/                       # Паспорт набору даних та звіт
    lab-3/                       # Результати індексування та звіт
    lab-4/
        figures/                 # Графіки та скриншоти
        retrieval_results.json   # Результати оцінювання пошуку
        generation_results.json  # Результати наскрізного тестування
        cli_example.json         # Приклад структурованої відповіді
        report.md                # Звіт ЛБ4

.env.example                     # Шаблон змінних середовища
.gitignore
requirements.txt
README.md
```

## Характеристики корпусу

| Параметр | Значення |
|---|---|
| Джерело | arXiv |
| Категорія | cs.CL |
| Період | 01.01.2025–31.03.2025 |
| Кількість публікацій | 3 000 |
| Кількість чанків | 4 120 |
| Розмір чанка | До 256 токенів |
| Перекриття | 15% |
| Кількість векторів | 4 120 |
| Розмірність векторів | 384 |
| Розмір індексу ЛБ3 | 48,36 МБ |
| Оцінювальний набір | 25 запитів |

## Встановлення

Команди наведено для Windows PowerShell.
Проєкт перевірено у середовищі Python 3.13.2.

### Клонування репозиторію

```powershell
git clone https://github.com/NureShpakDenys/rag-project-shpak.git
cd rag-project-shpak
```

### Створення віртуального середовища

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Встановлення залежностей

```powershell
python -m pip install -r requirements.txt
python -m pip check
```

### Налаштування Gemini API

Для генерації відповідей необхідний API-ключ Google AI Studio.

Створити локальний файл `.env` на основі шаблону:

```powershell
Copy-Item .env.example .env
```

У файлі `.env` вказати власний ключ:

```dotenv
GEMINI_API_KEY=your_gemini_api_key_here
```

Файл `.env` виключено з відстеження Git.
Справжній API-ключ не повинен потрапляти до репозиторію.

Отримання ключа: https://aistudio.google.com/apikey

Для окремого запуску алгоритмів пошуку та оцінювання якості пошуку ключ Gemini не потрібен.

## Швидкий запуск

Підготовлений корпус та побудований векторний індекс збережено в репозиторії. Для звичайного запуску системи повторно виконувати збір даних та індексування не потрібно.

Під час першого запуску може знадобитися завантаження моделі ембедингів із Hugging Face.

```powershell
python -m src.rag_cli --query "What risks arise when injecting new factual knowledge into pretrained language models through low-rank adapters?"
```

Перегляд доступних параметрів:

```powershell
python -m src.rag_cli --help
```

## Параметри конфігурації

Основні параметри зберігаються у `config/config.yaml`.

| Параметр | Значення |
|---|---|
| Версія проєкту | 0.4.0-lab4 |
| Пристрій обчислень | CPU |
| Метрика відстані | cosine |
| HNSW M | 16 |
| HNSW ef_construction | 100 |
| HNSW ef_search | 100 |
| BM25 k1 | 1,5 |
| BM25 b | 0,75 |
| RRF k | 60 |
| Кількість кандидатів від кожного алгоритму | 10 |
| Кількість фрагментів контексту | 5 |
| Модель генерації | gemini-3.1-flash-lite |

## Запуск окремих етапів

### ЛБ2. Збір та підготовка даних

```powershell
python src/ingestion/pipeline.py
```

### ЛБ3. Побудова векторного індексу

```powershell
python src/embeddings/build_index.py
```

### ЛБ3. Семантичний пошук

```powershell
python src/embeddings/search.py --query "How can perplexity be used to prune unnecessary steps in Chain-of-Thought reasoning?"
```

### ЛБ3. Валідація та оцінювання пошуку

```powershell
python src/evaluation/validate_eval_set.py
python src/evaluation/eval_retrieval.py
```

### ЛБ4. Розріджений пошук BM25

```powershell
python -m src.retrieval.bm25_search --query "How do the Open Floor Protocol and Total Hallucination Score coordinate multi-agent hallucination mitigation?"
```

### ЛБ4. Гібридний пошук RRF

```powershell
python -m src.retrieval.hybrid_search --query "What risks arise when injecting new factual knowledge into pretrained language models through low-rank adapters?"
```

Для зміни кількості результатів використовується параметр `--top-k`.

```powershell
python -m src.retrieval.hybrid_search --query "Natural language processing" --top-k 10
```

## ЛБ4. Інтегрована RAG-система

### Консольне виведення

```powershell
python -m src.rag_cli --query "Can generative language models assist examiners in checking whether patent claims are novel compared to cited prior art?"
```

### Структурований JSON

```powershell
python -m src.rag_cli --query "How can multi-agent systems reduce hallucinations?" --json
```

### Збереження результатів у файл

```powershell
python -m src.rag_cli --query "How do the Open Floor Protocol and Total Hallucination Score coordinate multi-agent hallucination mitigation?" --output reports/lab-4/cli_example.json
```

### Перевірка відмови за недостатнього контексту

```powershell
python -m src.rag_cli --query "How can I prepare traditional Italian lasagna at home?"
```

Очікуване повідомлення:

```text
Insufficient information in the provided sources.
```

### Аргументи командного рядка

| Параметр | Призначення |
|---|---|
| `--query`, `-q` | Запит користувача |
| `--json` | Виведення JSON |
| `--output`, `-o` | Збереження результатів у файл |
| `--help`, `-h` | Довідкова інформація |

## Контракт інтерфейсу

Мовна модель отримує пронумеровані фрагменти наукових публікацій і формує відповідь із цитуваннями у форматі `[1]`, `[2]` тощо.

Валідатор перевіряє:

- наявність тексту відповіді;
- формат цитувань;
- наявність посилань на джерела;
- належність цитованих номерів поточному контексту;
- відповідність номерів реальним ідентифікаторам чанків;
- стандартну відмову за недостатності інформації.

У разі некоректної відповіді виконується одна повторна генерація. Якщо повторна перевірка завершується невдало, користувач отримує повідомлення про невпевненість.

| Статус | Значення |
|---|---|
| `validated` | Відповідь пройшла формальну перевірку |
| `insufficient_context` | Недостатньо інформації у джерелах |
| `validation_failed` | Обидві спроби не пройшли перевірку |

## Автоматизоване тестування

### Щільний пошук

```powershell
python -c "import runpy; runpy.run_path('tests/test_dense.py', run_name='__main__')"
```

### Алгоритм RRF

```powershell
python -c "import runpy; runpy.run_path('tests/test_rrf.py', run_name='__main__')"
```

### Формування промпта

```powershell
python -c "import runpy; runpy.run_path('tests/test_prompt.py', run_name='__main__')"
```

### Контракт інтерфейсу

```powershell
python -m unittest discover -s tests -p "test_validator.py" -v
```

Реалізовано 14 модульних тестів, включно з перевіркою повторної генерації та обробки некоректних цитувань.

### Генерація відповідей

```powershell
python -c "import runpy; runpy.run_path('tests/check_generation.py', run_name='__main__')"
```

Остання команда виконує запити до Gemini API.

## Експериментальне дослідження

### Порівняння алгоритмів пошуку

```powershell
python -m src.evaluation.eval_lab4
```

Експеримент проведено на 25 запитах із трьома повтореннями вимірювання часу після прогріву пошукових модулів.

| Алгоритм | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Середній час, мс |
|---|---:|---:|---:|---:|---:|
| Dense | 88% | 92% | 96% | 90,67% | 50,34 |
| BM25 | 80% | 96% | 96% | 88,00% | 41,08 |
| Hybrid RRF | 76% | 100% | 100% | 86,00% | 92,70 |

Гібридний пошук забезпечив потрапляння еталонного фрагмента до п'яти найкращих результатів для всіх 25 контрольних запитів.

![Порівняння якості пошуку](reports/lab-4/figures/retrieval_quality.png)

![Порівняння часу пошуку](reports/lab-4/figures/retrieval_latency.png)

Детальні результати доступні у [retrieval_results.json](reports/lab-4/retrieval_results.json).

### Наскрізне тестування RAG-системи

```powershell
python -m src.evaluation.eval_generation
```

Використано п'ять запитів із відомими еталонними фрагментами, один порівняльний та один сторонній запит.

| Показник | Значення |
|---|---:|
| Загальна кількість запитів | 7 |
| Виконані запити | 7 |
| Помилки виконання | 0 |
| Відповіді з валідними цитуваннями | 6 |
| Стандартні відмови | 1 |
| Знайдені еталонні фрагменти | 5 із 5 |
| Процитовані еталонні фрагменти | 5 із 5 |
| Повторні генерації | 0 |
| Середній час пошуку | 106,38 мс |
| Середній час генерації | 1022,07 мс |
| Середній загальний час | 1129,66 мс |

Скрипт підтримує проміжне збереження та відновлення результатів. Для повного повторного експерименту необхідно попередньо перемістити наявний файл `generation_results.json` до резервного каталогу.

Детальні результати доступні у [generation_results.json](reports/lab-4/generation_results.json).

## Приклад роботи системи

![Приклад роботи RAG CLI](reports/lab-4/figures/rag_cli.png)

![Приклад відмови за недостатності контексту](reports/lab-4/figures/rag_cli_refusal.png)

## Обмеження системи

- Корпус обмежений анотаціями публікацій arXiv категорії `cs.CL` за перший квартал 2025 року.
- Для генерації відповідей необхідні підключення до мережі та доступ до Gemini API.
- Час генерації залежить від доступності зовнішнього сервісу.
- Формальна перевірка цитувань не гарантує повної змістової відповідності кожного твердження джерелу.
- Результати експериментів характеризують використаний оцінювальний набір.

## Лабораторні роботи

| Тег | Зміст |
|---|---|
| `lab-1` | Проєктування RAG-системи |
| `lab-2` | Збір, очищення та чанкування даних |
| `lab-3` | Векторні представлення даних та індекс Chroma |
| `lab-4` | Алгоритми пошуку, генерація відповідей та інтеграція RAG-системи |

## Звіти

- [Матеріали ЛБ1](reports/lab-1/)
- [Матеріали ЛБ2](reports/lab-2/)
- [Матеріали ЛБ3](reports/lab-3/)
- [Звіт ЛБ4](reports/lab-4/report.md)