import httpx
from qdrant_client import QdrantClient

from config import settings
from ingest import COLLECTION, embed


def retrieve(question: str, top_k: int = 4) -> list[dict]:
    """Return the top_k chunks most similar in meaning to the question."""
    client = QdrantClient(url=settings.qdrant_url)
    query_vector = embed([question])[0]
    result = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        limit=top_k,
    )
    return [
        {
            "text": point.payload["text"],
            "source": point.payload["source"],
            "page": point.payload["page"],
            "score": point.score,
        }
        for point in result.points
    ]


SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using ONLY the context provided. "
    "If the answer is not in the context, say: I could not find this in the documents. "
    "Mention the page numbers you used."
)


def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[Source: {c['source']}, page {c['page']}]\n{c['text']}" for c in chunks
    )


def answer(question: str, top_k: int = 4) -> dict:
    """Retrieve chunks, ask Llama to answer from them, return answer + sources."""
    chunks = retrieve(question, top_k)
    user_message = f"Context:\n{build_context(chunks)}\n\nQuestion: {question}"

    response = httpx.post(
        f"{settings.ollama_url}/api/chat",
        json={
            "model": settings.llm_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=300,
    )
    response.raise_for_status()

    return {
        "answer": response.json()["message"]["content"],
        "sources": [
            {"source": c["source"], "page": c["page"], "score": round(c["score"], 3)}
            for c in chunks
        ],
    }