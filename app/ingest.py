import os
import uuid

import httpx
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from config import settings


def read_pdf(path: str) -> list[dict]:
    """Return a list of {"page": number, "text": text} for each page."""
    reader = PdfReader(path)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": number, "text": text})
    return pages


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into chunks of `size` characters that overlap by `overlap`."""
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks

def embed(texts: list[str]) -> list[list[float]]:
    """Send texts to Ollama and return one vector per text."""
    response = httpx.post(
        f"{settings.ollama_url}/api/embed",
        json={"model": settings.embed_model, "input": texts},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["embeddings"]

COLLECTION = "documents"


def ingest_pdf(path: str) -> int:
    """Read a PDF, embed its chunks, store them in Qdrant. Return chunk count."""
    client = QdrantClient(url=settings.qdrant_url)
    source = os.path.basename(path)

    points = []
    for page in read_pdf(path):
        chunks = chunk_text(page["text"])
        vectors = embed(chunks)
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}-{page['page']}-{i}"))
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={"text": chunk, "source": source, "page": page["page"]},
                )
            )

    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=len(points[0].vector), distance=Distance.COSINE),
        )

    for start in range(0, len(points), 100):
        client.upsert(collection_name=COLLECTION, points=points[start:start + 100])
    return len(points)