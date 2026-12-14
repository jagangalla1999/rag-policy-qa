"""Policy Q&A with retrieval and mandatory citations.

Pipeline:
  1. chunk   - split Markdown policies into sections (one chunk per heading)
  2. retrieve- BM25 ranking over chunks (pure Python, no vector DB needed)
  3. answer  - Claude answers ONLY from the retrieved chunks and must cite them
               as [doc#section]; without an API key, an extractive fallback
               returns the best-matching sentences with their citations
  4. guard   - if the top retrieval score is too low, refuse ("not in policy")
               instead of guessing

    python rag.py "How much can I spend on hotels in Boston?"
"""
from __future__ import annotations

import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

POLICY_DIR = Path(__file__).parent / "policies"
STOP = set("a an the and or of to in on for is are be by with at from as it this that what how when do does can i my we our you your must may per policy policie employee company".split())


@dataclass
class Chunk:
    id: str
    doc: str
    heading: str
    text: str


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9$]+", text.lower())
    return [t.rstrip("s") if len(t) > 4 else t for t in toks if t not in STOP]


def load_chunks(folder: Path = POLICY_DIR) -> list[Chunk]:
    chunks = []
    for f in sorted(folder.glob("*.md")):
        title = f.stem
        for block in re.split(r"\n(?=## )", f.read_text()):
            m = re.match(r"## (\d+)\.?\s*(.*)", block)
            if not m:
                continue
            body = block.split("\n", 1)[1].strip()
            chunks.append(Chunk(f"{title}#{m.group(1)}", title, m.group(2).strip(), body))
    return chunks


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.docs = [tokenize(c.heading + " " + c.text) for c in chunks]
        self.avg = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - v + 0.5) / (v + 0.5)) for t, v in df.items()}
        self.tf = [Counter(d) for d in self.docs]
        self.k1, self.b = k1, b

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(self.docs[i]) / self.avg))
            scores.append((self.chunks[i], s))
        return sorted(scores, key=lambda x: -x[1])[:k]


MIN_SCORE = 3.0  # below this, the question is treated as not covered by policy

SYSTEM = (
    "You answer employee questions using ONLY the policy excerpts provided. "
    "Cite every claim with the excerpt id in square brackets, e.g. [travel_expense_policy#2]. "
    "If the excerpts do not contain the answer, reply exactly: Not covered by the policies I have."
)


def answer_with_claude(question: str, hits: list[tuple[Chunk, float]]) -> str:
    import anthropic  # imported lazily so the offline mode needs no SDK

    context = "\n\n".join(f"[{c.id}] {c.heading}\n{c.text}" for c, _ in hits)
    msg = anthropic.Anthropic().messages.create(
        model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-5"),
        max_tokens=400,
        system=SYSTEM,
        messages=[{"role": "user", "content": f"Policy excerpts:\n{context}\n\nQuestion: {question}"}],
    )
    return msg.content[0].text


def answer_extractive(question: str, hits: list[tuple[Chunk, float]]) -> str:
    q = set(tokenize(question))
    best = []
    for c, _ in hits[:2]:
        for sent in re.split(r"(?<=\.)\s+", c.text):
            overlap = len(q & set(tokenize(sent)))
            if overlap:
                best.append((overlap, f"{sent} [{c.id}]"))
    best.sort(key=lambda x: -x[0])
    return " ".join(s for _, s in best[:2])


def ask(question: str, index: BM25 | None = None) -> dict:
    index = index or BM25(load_chunks())
    hits = index.search(question)
    if not hits or hits[0][1] < MIN_SCORE:
        return {"answer": "Not covered by the policies I have.", "citations": [], "mode": "refused"}
    use_llm = bool(os.environ.get("ANTHROPIC_API_KEY"))
    text = answer_with_claude(question, hits) if use_llm else answer_extractive(question, hits)
    return {"answer": text, "citations": [c.id for c, _ in hits], "mode": "claude" if use_llm else "extractive"}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is the hotel limit in Boston?"
    r = ask(q)
    print(r["answer"])
    print("sources:", ", ".join(r["citations"]), f"({r['mode']})")
