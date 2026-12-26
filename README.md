                                                                        # LeaseLens AI

**Finds unfair clauses in Vietnamese rental contracts, and checks every law it cites in code before showing it.**

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI 0.168](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![Gemini API](https://img.shields.io/badge/Gemini_API-3.5_flash--lite-4285F4?logo=googlegemini&logoColor=white)
![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![194 tests passed](https://img.shields.io/badge/Pytest-194_passed-0A9EDC?logo=pytest&logoColor=white)
![MIT license](https://img.shields.io/badge/License-MIT-475569)

> **For informational & educational purposes only — not legal advice.** The law excerpts reflect Vietnamese law as of December 2026. Check the official text or ask a lawyer before you sign.

- **Three inputs, one pipeline:** paste the contract, or upload a PDF or a photo.
- **Grounded in current law:** hybrid retrieval gives the model excerpts from Luật Nhà ở 2023, Bộ luật Dân sự 2015, Luật Cư trú 2020, Hiến pháp 2013 and Thông tư 60/2025/TT-BCT.
- **Citations verified by code:** a rule-based verifier accepts a citation only if it matches an excerpt the model was given. The model cannot mark its own citations as verified.
- **Personal data masked first:** names, CCCD numbers, phones, bank accounts and emails are replaced locally before the audit. Photos are the one exception, see [Limitations](#methodology-and-limitations).
- **Measured, with the errors published:** No-RAG and RAG are compared on 30 synthetic contracts.

## Demo

A real `gemini-3.5-flash-lite` audit of the synthetic contract [`sample_risky_lease.pdf`](docs/samples/sample_risky_lease.pdf):

![Auditor tab showing a 90 out of 100 high-risk lease, the redacted contract with highlighted clauses, and a verified citation](docs/assets/ui_auditor.png)

| Benchmark | Law corpus & architecture |
| --- | --- |
| ![Benchmark tab with headline metrics, the No-RAG vs RAG table and the quality chart](docs/assets/ui_benchmark.png) | ![Law Corpus tab with the six pipeline steps and the searchable table of law excerpts](docs/assets/ui_architecture.png) |

## Architecture

```mermaid
flowchart TD
    A[Text] --> L
    B[PDF] --> L
    C[Photo] --> L
    L[Document Loader<br/>size, type and text-layer checks] -->|text, PDF| P
    L -->|photo| O[[Gemini Vision OCR<br/>sees the unredacted photo]]
    O --> P[Local PII Redactor<br/>names, CCCD, phones, accounts, emails]
    P --> R[Hybrid Retriever<br/>BM25 + Dense + RRF, one query per clause]
    K[(Legal corpus<br/>25 excerpts)] --> R
    R -->|top 12 excerpts| G[[Gemini API<br/>structured JSON output]]
    P -->|masked contract| G
    G --> V[Pydantic schema +<br/>Programmatic Citation Verifier]
    K --> V
    V --> U[Editorial Web UI<br/>score, clauses, law excerpts, counter-clauses]
```

Dense retrieval also uses the Gemini API: it embeds the masked clauses, never the original ones.

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Web UI |
| `GET /api/health` | Status, models, corpus size, and whether a key is configured (never the key) |
| `POST /api/audit/text` | JSON: `text`, `mode` (`rag` or `no_rag`) |
| `POST /api/audit/file` | Multipart: `file` (PDF up to 15 pages, PNG, JPG or WEBP, max 10 MB), `mode` |
| `GET /api/corpus` | Every law excerpt |
| `GET /api/benchmark` | Metrics and citation errors from the saved report |
| `GET /api/samples` | Synthetic test contracts |

## Benchmark and ablation

One full run on 25 December 2026 with `gemini-3.5-flash-lite` at temperature 0, `gemini-embedding-001` and `TOP_K = 12`. Every number comes from [`benchmark_report.json`](eval/results/benchmark_report.json), which holds all 60 audits.

### Retrieval: 25 queries

| Metric | BM25 | Dense | Hybrid RRF |
| --- | ---: | ---: | ---: |
| Recall@3 | 90.0% | **100.0%** | 98.0% |
| Recall@5 | 98.0% | **100.0%** | 98.0% |
| MRR | 0.851 | **0.960** | **0.960** |

![Recall@3, Recall@5 and MRR for BM25, dense and hybrid retrieval](docs/assets/eval_retrieval_comparison.png)

**Hybrid does not beat dense here.** On short, single-topic queries over a small corpus, dense retrieval alone is as good or slightly better. The app still uses hybrid because BM25 adds an exact-term signal, but this benchmark does not show a gain from it.

### End to end: 30 synthetic contracts

22 contracts contain unfair clauses and 8 are fair.

| Metric | `no_rag` | `rag` | Change |
| --- | ---: | ---: | ---: |
| Contract risk accuracy | 100.0% | 100.0% | 0 |
| False positive rate | 0.0% | 0.0% | 0 |
| Clause category F1 | 100.0% | 100.0% | 0 |
| Citation grounding | 31.6% | **100.0%** | +68.4 pts |
| Citation accuracy | 31.6% | **97.6%** | +66.0 pts |
| Gold law article recall | 25.5% | **80.9%** | +55.3 pts |
| Hallucinated law rate (unconfirmed) | 68.4% | **0.0%** | −68.4 pts |
| Proven outdated law | 10.5% | **0.0%** | −10.5 pts |
| JSON schema validity | 100.0% | 100.0% | 0 |
| Mean latency | **2,852 ms** | 3,056 ms | +7.1% |
| P95 latency | **4,294 ms** | 4,868 ms | +13.4% |
| Average total tokens | **1,740** | 3,925 | 2.26× |

![Audit quality for No-RAG and Hybrid RAG](docs/assets/eval_rag_vs_norag.png)

- **Grounding:** share of citations the verifier confirmed. RAG must match a retrieved excerpt down to the clause. No-RAG only has to name an article that is in the corpus, which favors the baseline.
- **Accuracy:** share of citations that name an article labeled as correct for that contract.
- **Hallucinated:** the verifier could not confirm the citation. Of the 38 No-RAG citations, 26 were unconfirmed: 4 are proven to cite a superseded law, 21 name an article outside the corpus, and 1 names a law the parser cannot read. The corpus covers only part of each law, so "unconfirmed" is not the same as "proven false".

**What RAG buys is citations, not detection.** Both modes found every unfair clause in this set.

## Error analysis and engineering insights

### Without retrieval, the model remembers old law

| Contracts | No-RAG cited | RAG cited | Problem |
| --- | --- | --- | --- |
| `risky_02` | Khoản 1 `Điều 132 Luật Nhà ở 2023` | Khoản 1 and 4 `Điều 172 Luật Nhà ở 2023` | Right law, old article number |
| `risky_09`, `risky_19` | `Điều 132 Luật Nhà ở 2014` | Khoản 4 `Điều 172 Luật Nhà ở 2023` | Superseded law |
| `risky_17` | Khoản 1 Điều 11 `Thông tư 09/2023/TT-BCT` | Điểm c Khoản 5 Điều 12 `Thông tư 60/2025/TT-BCT` | Expired circular |
| `risky_11`, `risky_21` | Điều 30 Luật Cư trú 2020 | Khoản 1 Điều 27 Luật Cư trú 2020 | Not the labeled article |

In the 2014 housing law, ending a lease unilaterally was Điều 132. The 2023 law moved it to Điều 172. The baseline often updates the year but keeps the old number: `Điều 132 Luật Nhà ở 2023` appears in five contracts. The citation looks current, and only a check against the text exposes it.

### Why RAG stayed at 0% hallucination when retrieval failed

In `risky_17` the landlord-termination excerpts were not retrieved. RAG still reported the clause, but with `citations: []`. The prompt tells the model to leave the list empty when no excerpt supports the finding, and the verifier would have flagged anything else. The No-RAG run cited `Điều 132 Luật Nhà ở 2023` for the same clause.

A verified citation is real and was retrieved. It is not always the best one. In `risky_14` the right article was missing too, and RAG cited Khoản 2 Điều 22 Hiến pháp 2013, which fits the clause poorly. In `risky_15` it cited Điều 473 Bộ luật Dân sự 2015 in place of the labeled article, the one inaccurate citation out of 42.

### The bottleneck is the shared context budget

RAG missed 9 of the 47 gold articles. In 7 of those cases the excerpt never reached the model, and in the other 2 it was there but not cited. Context recall is 84.5%, which is the main reason gold law article recall stops at 80.9%.

Retrieval already searches clause by clause, but all clauses then compete for the same 12 slots. A contract with several unfair clauses loses some of the law it needs. Clause-level decomposition, where each clause gets its own small context and its own check, should remove that competition and keep context size stable as the corpus grows. The cost is more model calls per contract. It is the next experiment, not a measured result.

### Cost and latency

RAG adds 7.1% to mean latency and uses 2.26× the tokens. All of the growth is input: 1,220 to 3,413 tokens per contract, while output stayed level at 519 and 512. Each mode ran once, so treat the latency gap as indicative.

## Methodology and limitations

**Dataset**

- [`contracts_dataset.jsonl`](eval/contracts_dataset.jsonl) is a curated synthetic dataset that models real Vietnamese rental patterns. It contains no real user contracts. The author reviewed the labels.
- Detection hits the 100% ceiling, so this set cannot show which mode detects better. Real contracts are longer, messier and more ambiguous.
- `TOP_K = 12` is almost half of a 25-excerpt corpus, and it was chosen on these same 30 contracts. Expect lower context recall on a full legal database.
- This compares a zero-shot baseline with an engineered RAG system. Few-shot examples exist only in the [RAG prompt](prompts/rag_grounded.yaml), not in the [baseline](prompts/baseline_no_rag.yaml), so the gain is not from retrieval alone.
- PDF and photo input are outside the benchmark. Each was checked once, live, on a synthetic sample.

**Law**

- The [corpus](data/legal_corpus.jsonl) holds 25 edited excerpts from 18 articles, taken mostly from an unofficial legal site and not compared with the official gazette (Công báo).
- Luật Nhà ở 2023 applies until 30/06/2027. Luật Nhà ở 2026 replaces it on 01/07/2027, and the corpus must be updated then.
- Water tariffs vary by province, so the app does not check water prices against a legal limit.

**Privacy**

- The PII redactor does not mask street addresses, and rules can miss unusual formats. Masked text is not anonymous.
- **Photos are sent to Gemini before redaction**, because the text has to be read first. Cover personal details, or paste the text instead.
- Masked contract text goes to the Gemini API. The server stores no contracts.
- There is no login or rate limit. Add both, and a request size limit at the proxy, before putting the app on a public address.

## Quickstart

You need Python 3.11 or newer and a [Gemini API key](https://aistudio.google.com/apikey).

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env   # then set GEMINI_API_KEY in .env
.venv\Scripts\python -m uvicorn app.main:app
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env          # then set GEMINI_API_KEY in .env
.venv/bin/python -m uvicorn app.main:app
```

Open <http://127.0.0.1:8000>. The Auditor starts with a saved sample report. Load a test contract or your own, then click **Audit Contract**. Each audit makes real Gemini calls. The first RAG audit also embeds the corpus and caches the vectors in `data/`.

> **Which key is used?** A `GEMINI_API_KEY` system environment variable overrides `.env`. If a change to `.env` seems to have no effect, check your system variables.

### Tests, benchmark and charts

The commands below use the Windows path. On macOS or Linux, replace `.venv\Scripts\python` with `.venv/bin/python`.

```powershell
# 194 tests, offline, no key needed
.venv\Scripts\python -m pytest -v

# Redraw both charts from the saved report, no API calls
.venv\Scripts\python eval/visualize.py --from-report eval/results/benchmark_report.json

# Try the benchmark pipeline offline with simulated predictions
.venv\Scripts\python eval/run_eval.py --dry-run

# Run the real benchmark: 60 audits, overwrites benchmark_report.json
.venv\Scripts\python eval/run_eval.py

# Redraw the sample PDF and photo
.venv\Scripts\python scripts/generate_sample_contracts.py
```

## Repository structure

```text
leaselens-ai/
├── app/
│   ├── main.py                    # FastAPI routes and error mapping
│   ├── samples.py                 # Synthetic test contracts
│   └── static/                    # index.html, styles.css, app.js (no build step)
├── src/
│   ├── auditor.py                 # Orchestrator for text, PDF and photos
│   ├── document_loader.py         # File checks and PDF text extraction
│   ├── pii_redactor.py            # Local masking rules
│   ├── retriever.py               # BM25, embeddings and RRF
│   ├── llm_client.py              # Gemini client, transcription, retries
│   ├── citation_verifier.py       # Checks citations against the corpus
│   ├── corpus.py                  # Corpus loader and article parser
│   ├── prompt_loader.py           # Versioned YAML prompts
│   ├── schemas.py                 # Pydantic models
│   └── config.py                  # Settings from the environment or .env
├── data/legal_corpus.jsonl        # 25 law excerpts
├── prompts/                       # baseline_no_rag.yaml, rag_grounded.yaml
├── eval/
│   ├── contracts_dataset.jsonl    # 30 synthetic labeled contracts
│   ├── retrieval_queries.jsonl    # 25 labeled queries
│   ├── run_eval.py                # Benchmark CLI
│   ├── metrics.py
│   ├── visualize.py               # Charts from a saved report
│   └── results/benchmark_report.json
├── scripts/generate_sample_contracts.py
├── docs/
│   ├── assets/                    # Charts and UI screenshots
│   └── samples/                   # Synthetic PDF and photo
├── tests/                         # 194 offline tests
├── requirements.txt
└── LICENSE
```

## License

[MIT](LICENSE) © 2026 Ho Trong Phuc
