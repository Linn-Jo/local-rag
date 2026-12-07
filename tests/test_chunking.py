import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from ingest import chunk_text


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == []


def test_short_text_stays_one_chunk():
    assert chunk_text("hello world") == ["hello world"]


def test_chunks_overlap_by_150_characters():
    text = "".join(chr(97 + i % 26) for i in range(1000))
    chunks = chunk_text(text, size=800, overlap=150)
    assert len(chunks) == 2
    assert chunks[0][-150:] == chunks[1][:150]