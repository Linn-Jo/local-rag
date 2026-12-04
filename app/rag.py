import httpx
import json
import time 

from config import settings
from ingest import COLLECTION, embed
from logs import log_request
from qdrant_client import QdrantClient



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
    """Retrieve chunks, ask the LLM to answer from them, return answer + sources."""
    started = time.perf_counter()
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
    data = response.json()

    log_request(
        endpoint="ask",
        model=settings.llm_model,
        latency_s=round(time.perf_counter() - started, 2),
        prompt_tokens=data.get("prompt_eval_count", 0),
        completion_tokens=data.get("eval_count", 0),
        sources=len(chunks),
        question_chars=len(question),
    )

    return {
        "answer": data["message"]["content"],
        "sources": [
            {"source": c["source"], "page": c["page"], "score": round(c["score"], 3)}
            for c in chunks
        ],
    }


def answer_stream(question: str, top_k: int = 4):
    """Yield the answer as Server-Sent Events: sources first, then tokens, then done."""
    started = time.perf_counter()
    chunks = retrieve(question, top_k)
    sources = [
        {"source": c["source"], "page": c["page"], "score": round(c["score"], 3)}
        for c in chunks
    ]
    yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

    user_message = f"Context:\n{build_context(chunks)}\n\nQuestion: {question}"
    payload = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        "stream": True,
        "options": {"temperature": 0},
    }

    prompt_tokens = completion_tokens = 0
    with httpx.stream("POST", f"{settings.ollama_url}/api/chat", json=payload, timeout=300) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            token = data.get("message", {}).get("content", "")
            if token:
                yield f"data: {json.dumps({'type': 'token', 'text': token})}\n\n"
            if data.get("done"):
                prompt_tokens = data.get("prompt_eval_count", 0)
                completion_tokens = data.get("eval_count", 0)
                break

    log_request(
        endpoint="ask_stream",
        model=settings.llm_model,
        latency_s=round(time.perf_counter() - started, 2),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        sources=len(chunks),
        question_chars=len(question),
    )
    yield f"data: {json.dumps({'type': 'done'})}\n\n"