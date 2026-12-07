# Local RAG

![CI](https://github.com/Linn-Jo/local-rag/actions/workflows/ci.yml/badge.svg)

Ask questions about your own PDFs and get answers with **page citations**. Everything runs locally with Ollama, so no document or question leaves your machine. This keeps the system simple to run in a GDPR-sensitive setting.

**Stack:** Python, FastAPI, Ollama (Llama 3.2, Qwen 2.5), Qdrant, Docker Compose, Loki, Grafana, GitHub Actions.

## How it works

```mermaid
flowchart LR
  PDF[PDF] -->|ingest| API[FastAPI]
  API -->|chunks| EMB[Ollama embeddings]
  EMB --> Q[(Qdrant)]
  U[Question] -->|ask| API
  API -->|similarity search| Q
  API -->|top 4 chunks + question| LLM[Ollama LLM]
  LLM -->|answer + sources| U
  API -.JSON logs.-> A[Alloy] --> L[Loki] --> G[Grafana]
```

1. **Ingest:** each PDF page is split into 800-character chunks (150 overlap), embedded with `nomic-embed-text` (768 dimensions) and stored in Qdrant with source and page number.
2. **Retrieve:** the question is embedded the same way, and the 4 closest chunks are fetched (cosine similarity).
3. **Generate:** the LLM answers only from those chunks. If the answer is not in them, it says so. Temperature is 0, so answers are repeatable.

## Features

- `POST /ingest` uploads a PDF. `POST /ask` returns an answer with sources. `POST /ask/stream` streams the answer word by word (Server-Sent Events).
- A chat page at `/` for demos.
- **Model-agnostic:** the model is one setting (`LLM_MODEL`), no code change.
- Refuses to answer when the documents don't contain the answer.
- Structured JSON logs (latency, token counts, model) collected by Alloy into Loki, with a Grafana dashboard. Logs store the question length, not the question text.
- CI on every push: lint (ruff), unit tests (pytest), Docker build.

## Quick start

Requires Docker.

```bash
git clone https://github.com/Linn-Jo/local-rag.git
cd local-rag
docker compose up -d
docker compose exec ollama ollama pull llama3.2:3b
docker compose exec ollama ollama pull nomic-embed-text
curl -X POST localhost:8001/ingest -F "file=@your-document.pdf"
```

Then open http://localhost:8001 and ask a question.

| Service | URL |
|---|---|
| Chat page and API docs | http://localhost:8001 and http://localhost:8001/docs |
| Grafana (login admin / admin) | http://localhost:3001 |

### Switch the model
```bash
docker compose exec ollama ollama pull qwen2.5:3b
echo "LLM_MODEL=qwen2.5:3b" >
