import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import BM25, ask, load_chunks  # noqa: E402


def test_chunks_have_section_ids():
    ids = [c.id for c in load_chunks()]
    assert "travel_expense_policy#2" in ids and len(ids) == 15


def test_answer_cites_the_right_section(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = ask("What is the nightly hotel limit in Boston?")
    assert "[travel_expense_policy#2]" in r["answer"] and "$250" in r["answer"]


def test_out_of_scope_is_refused(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = ask("What is the parental leave policy?")
    assert r["mode"] == "refused" and r["citations"] == []
