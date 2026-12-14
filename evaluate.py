"""Retrieval evaluation: does the right policy section appear in the top-k results,
and are out-of-scope questions refused instead of answered?"""
import json
from pathlib import Path

from rag import MIN_SCORE, BM25, load_chunks

cases = json.loads((Path(__file__).parent / "eval_set.json").read_text())
index = BM25(load_chunks())
hit1 = hit3 = answerable = refused_ok = unanswerable = 0
for c in cases:
    res = index.search(c["q"], k=3)
    top = res[0][1] if res else 0
    if c["expect"] is None:
        unanswerable += 1
        refused_ok += top < MIN_SCORE
        continue
    answerable += 1
    ids = [ch.id for ch, _ in res]
    hit1 += ids[0] == c["expect"]
    hit3 += c["expect"] in ids
    if c["expect"] not in ids:
        print("MISS:", c["q"], "->", ids)
print(f"answerable questions : {answerable}")
print(f"hit@1                : {hit1}/{answerable} ({100*hit1/answerable:.0f}%)")
print(f"hit@3                : {hit3}/{answerable} ({100*hit3/answerable:.0f}%)")
print(f"out-of-scope refused : {refused_ok}/{unanswerable}")
