---
title: UniAssist
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# UniAssist — Adaptive-RAG for Bangladeshi Private University Admissions

A clean, modular Adaptive-RAG web assistant for Bangladeshi students asking about private university admissions in **English**, **বাংলা (Bangla)**, and **Banglish**.

## Project Structure

```text
UniAssist/
├── web_app/          # FastAPI backend (app.py) + chat frontend (static/)
├── classifier/       # Fine-tuned FLAN-T5-small Adaptive-RAG router + training & baselines
├── embeddings/       # Multilingual E5 embedding encoder (passage:/query: prefixes, L2 normalized)
├── vector_db/        # FAISS IndexIVFPQ builder (build_ivfpq.py) & dense retriever (faiss_store.py)
├── llm/              # Gemini primary + Groq fallback client, prompts, cache & A/B/C pipeline
├── data/             # raw/ (13 universities), index/ (FAISS IVFPQ, 586 chunks), eval/, cache/
├── models/           # Active retrained FLAN-T5-small checkpoint
├── tests/            # Unit & API tests
├── config.py         # Config & .env loader
├── config.yaml       # All model, retrieval, and API settings
└── temp/             # Archived unused zips & backups (gitignored)
```

## Quick Start

```bash
# 1. Configure secrets in .env (never commit .env)
cp .env.example .env
# Add GEMINI_API_KEY=... and/or GROQ_API_KEY=...

# 2. Build the FAISS IndexIVFPQ vector database (13 universities, 586 chunks)
PYTHONPATH=. .venv/bin/python vector_db/build_ivfpq.py

# 3. Start the web app
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false \
  .venv/bin/uvicorn web_app.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

## Retrain the Classifier

```bash
PYTHONPATH=. .venv/bin/python classifier/train.py
```

Evaluates before vs after on `data/eval/classifier_test.csv` (`n=60`, held-out):
- Original checkpoint: `46.7%` accuracy, `0.369` macro-F1, `C=0.000`, `48.3%` under-routing
- Retrained checkpoint: `93.3%` accuracy, `0.934` macro-F1, `C=0.919`, `5.0%` under-routing

## Run Tests

```bash
.venv/bin/pytest -v
```
