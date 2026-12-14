# Policy Q&A with RAG and mandatory citations

**Employees ask HR, finance and IT policy questions in plain English. The answer comes only from the policy text, and every claim cites the exact section it came from.** If the policies don't cover the question, the system says so instead of guessing.

```
$ python rag.py "Do I need a receipt for a 40 dollar taxi?"
Ride-share and taxis are reimbursable with a receipt. [travel_expense_policy#4]
Receipts are required for every item over $25. [travel_expense_policy#5]
```

## The problem

Employees open tickets for questions the policy already answers. A chatbot that sounds confident but invents a hotel limit is worse than no bot. In a customer deployment, the bar is:

1. Answers are grounded in the source documents only.
2. Every answer is traceable to a section someone can open and check.
3. "I don't know" beats a wrong answer.
4. Retrieval quality is measured, not assumed.

## How it works

| Step | What happens |
|---|---|
| **Chunk** | Each Markdown policy is split by section heading, giving ids like `travel_expense_policy#2` |
| **Retrieve** | BM25 ranking in pure Python, with no vector database to run or pay for |
| **Guard** | If the best match scores below a threshold, the question is refused as out of scope |
| **Answer** | With `ANTHROPIC_API_KEY` set, Claude answers using only the retrieved excerpts and must cite each claim; the system prompt also forces a refusal when the excerpts don't hold the answer. Without a key, an extractive fallback returns the best-matching sentences with citations. |

## Evaluation (`python evaluate.py`)

The test set has 20 questions: 18 the policies answer, and 2 they don't.

| Metric | Result |
|---|---|
| Right section ranked first (hit@1) | **16 / 18 (89%)** |
| Right section in top 3 (hit@3) | **18 / 18 (100%)** |
| Out-of-scope questions refused by retrieval alone | 1 / 2 |

**Known limitation:** the out-of-scope question "How do I request a stock option grant?" shares the word *request* with the data-deletion section, so keyword retrieval lets it through. In Claude mode, the answer step still refuses, because the excerpt doesn't answer it. The next improvement would be a hybrid retriever (BM25 plus embeddings) and an LLM-graded answer check added to the evaluation.

## Run it

```bash
pip install -r requirements.txt
python rag.py "How many office days per week for hybrid employees?"   # extractive mode, no key needed
export ANTHROPIC_API_KEY=...                                           # optional: Claude answers with citations
python evaluate.py
pytest -q
```

To use your own documents, drop Markdown files with `## 1. Section` headings into `policies/`.

The three policies here (travel and expense, remote work, data retention) are **made-up samples** written for this demo.

**Stack:** Python · BM25 retrieval · Claude Messages API · pytest
