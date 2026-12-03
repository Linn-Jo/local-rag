import httpx
from fastapi import FastAPI

from config import settings

app = FastAPI(title="Local RAG")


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
    }