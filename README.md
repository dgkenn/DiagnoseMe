# DiagnoseME

DiagnoseME is a focused differential-diagnosis (DDx) engine for adult chest pain triage. It exposes a FastAPI service that parses history, ECG, laboratory, and imaging text inputs, retrieves supporting literature from PubMed abstracts, applies risk-driven red-flag overlays, and returns a ranked DDx with probabilistic scoring, rationales, and citations.

## Safety Notice
- Educational decision-support only; not a substitute for clinical judgment or emergency care.
- If life-threatening symptoms or red flags are present, seek emergency services immediately.
- Inputs are processed ephemerally in PUBLIC_MODE; no protected health information is stored.

## Features
- Rule-based HPI parsing with negation handling tailored to adult chest pain (≥18 years).
- PubMed/PMC-OA ingestion pipeline with DuckDB Parquet storage and FAISS vector index.
- Hybrid retrieval (bi-encoder embeddings + DuckDB BM25) and logistic re-ranking.
- Mandatory red-flag overlay for MI, Aortic Dissection, Pulmonary Embolism, Pneumothorax, Tamponade, and Boerhaave syndrome.
- Explainable outputs with feature alignment and PubMed abstract snippets.
- Iterative clarification loop that asks targeted questions when confidence is low.
- Comprehensive tests (pytest + httpx) and typed Pydantic v2 schemas.

## Quickstart
`ash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.ingest.pubmed_ingest --out data/parquet --queries data/seeds/queries.txt --since 2000
python -m src.ingest.normalize --in data/parquet --out data/parquet/normalized.parquet
python -m src.index.embed --in data/parquet/normalized.parquet --out data/index/embeddings.npy
python -m src.index.build_faiss --embed data/index/embeddings.npy --out data/index/faiss/index.faiss
uvicorn src.api.app:app --reload
`

## Running Tests
`ash
pytest -q
`

## API Overview
- POST /parse — Parse raw text + optional ECG, lab, imaging summaries into structured features.
- POST /ddx — Generate ranked differential with probabilities, rationales, and citations.
- POST /clarify — Request discriminative follow-up questions when confidence is low.
- POST /rerank — Supply answers to clarification prompts and refresh the DDx.
- POST /explain — Deep-dive rationale and evidence for a specific diagnosis.
- GET /health — Service readiness probe.

Swagger UI served at /docs by FastAPI.

## Configuration
Environment variables (see src/config.py):
- PUBLIC_MODE (default 	rue)
- DATA_DIR (default data/)
- MODEL_NAME (default intfloat/e5-large-v2)
- MAX_DOCS_PER_QUERY, RETRIEVAL_TOP_K, etc.

## Data & Licensing
- Ingestion restricted to PubMed abstracts and PMC Open Access content.
- Each record tracks license/attribution metadata; downstream responses never surface paywalled text.

## Repository Layout
`
.
├── README.md
├── requirements.txt
├── src/
│   ├── api/
│   │   ├── app.py
│   │   └── routers/
│   ├── config.py
│   ├── data_models.py
│   ├── ddx/
│   ├── ingest/
│   ├── index/
│   └── nlp/
├── data/
│   ├── parquet/
│   ├── index/
│   └── seeds/
└── tests/
    ├── fixtures/
    └── test_*.py
`

## Legal
DiagnoseME is provided "as is" without warranty. It does not provide medical advice, diagnosis, or treatment. Always consult licensed clinicians and emergency services when needed.

## Operational Verification (PowerShell)
1. `python -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`
4. `python -m src.ingest.pubmed_ingest --out data/parquet/mini_corpus.parquet --queries data/seeds/queries.txt --since 2000 --limit 300`
5. `python -m src.index.embed --in data/parquet/mini_corpus.parquet --out data/index/embeddings.npy`
6. `python -m src.index.build_faiss --embed data/index/embeddings.npy --out data/index/faiss/index.faiss`
7. `uvicorn src.api.app:app --host 0.0.0.0 --port 8000`
8. In a new terminal: `python scripts/smoke_test.py`

**Optional quick check**: `powershell -NoProfile -Command "& { Start-Process uvicorn -ArgumentList 'src.api.app:app','--host','0.0.0.0','--port','8000' -WindowStyle Hidden; Start-Sleep 5; python scripts/smoke_test.py; Stop-Process -Name uvicorn -ErrorAction SilentlyContinue }"`
