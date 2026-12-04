import os
import tempfile

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from config import settings
from ingest import ingest_pdf
from rag import answer, answer_stream

app = FastAPI(title="Local RAG")


class AskRequest(BaseModel):
    question: str
    top_k: int = 4


async def check(url: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.get(url)
        return "ok" if response.status_code == 200 else f"error {response.status_code}"
    except httpx.HTTPError:
        return "unreachable"


@app.get("/health")
async def health():
    ollama = await check(f"{settings.ollama_url}/api/tags")
    qdrant = await check(f"{settings.qdrant_url}/healthz")
    return {
        "status": "ok" if ollama == qdrant == "ok" else "degraded",
        "ollama": ollama,
        "qdrant": qdrant,
        "llm_model": settings.llm_model,
    }


@app.post("/ingest")
def ingest(file: UploadFile = File(...)):
    filename = os.path.basename(file.filename or "")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, filename)
        with open(path, "wb") as f:
            f.write(file.file.read())
        try:
            chunks = ingest_pdf(path)
        except IndexError:
            raise HTTPException(status_code=422, detail="No readable text found in this PDF")

    return {"source": filename, "chunks_stored": chunks}


@app.post("/ask")
def ask(request: AskRequest):
    return answer(request.question, request.top_k)


@app.post("/ask/stream")
def ask_stream(request: AskRequest):
    return StreamingResponse(
        answer_stream(request.question, request.top_k),
        media_type="text/event-stream",
    )

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))