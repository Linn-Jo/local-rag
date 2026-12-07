import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from rag import answer, retrieve

questions = json.loads((Path(__file__).parent / "questions.json").read_text())

hits = refusals = answerable = unanswerable = 0

for item in questions:
    question, pages = item["question"], item["pages"]

    if pages:
        answerable += 1
        retrieved = {c["page"] for c in retrieve(question)}
        ok = bool(retrieved & set(pages))
        hits += ok
        print(f"{'PASS' if ok else 'FAIL'} | {question} | expected {pages}, got {sorted(retrieved)}")
    else:
        unanswerable += 1
        reply = answer(question)["answer"]
        ok = "could not find" in reply.lower()
        refusals += ok
        print(f"{'PASS' if ok else 'FAIL'} | {question} | should refuse, got: {reply[:80]}")

print()
print(f"Retrieval hit rate: {hits}/{answerable}")
print(f"Correct refusals:   {refusals}/{unanswerable}")