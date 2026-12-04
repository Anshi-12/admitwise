# rag/ — AdmitWise knowledge base and assistant (Person 3)

Answers visa, post-study-work and program questions **only from official sources**, with a citation on every fact, and refuses to guess when the sources don't cover a question.

## Pipeline

```
sources.yaml (official gov pages) ─┐
data/programs.csv (Person 1 URLs) ─┴─> ingest.py ─> chunking.py ─> index.py
                                        fetch +      heading-aware   BM25 + Gemini embeddings
                                        extract      ~1000-char      (saved to store/index)
question ─> hybrid search (BM25 ∪ dense, Reciprocal Rank Fusion, 20 candidates)
         ─> rerank.py (Gemini grades 0–3, or a local cross-encoder) ─> top 6 chunks
         ─> answer.py (Gemini, numbered sources, [n] citations or ABSTAIN)
         ─> grounding check (drop invalid citations; no valid citation = abstain)
```

| File | What it does |
| --- | --- |
| `sources.yaml` | 19 official pages: US (USCIS, Study in the States, State Dept), Canada (IRCC), UK (GOV.UK), Germany (Make it in Germany, BAMF), Australia (Home Affairs, Study Australia) |
| `ingest.py` | Fetches pages, extracts main text (trafilatura, BeautifulSoup fallback), chunks them; adds program pages from `data/programs.csv` when it exists |
| `chunking.py` | Splits by headings and paragraphs; every chunk keeps its heading path and one paragraph of overlap |
| `embeddings.py` | Gemini embeddings, batched, with retries and an on-disk cache (never embeds the same text twice) |
| `index.py` | BM25 + dense search, country / program / topic filters, Reciprocal Rank Fusion |
| `rerank.py` | Second-stage reranking: `llm` (default), `cross-encoder`, or `none` |
| `answer.py` | `Assistant.ask()` for cited answers, `Assistant.explain()` for "why this program?" |
| `cache.py`, `warm_cache.py` | Demo-mode answer cache, filled with real answers before recording |
| `eval/` | 27 answerable questions with gold source pages, 6 out-of-scope questions, and the evaluation runner |

## Run it

From the repo root:

```bash
pip install -r app/requirements.txt
cp rag/.env.example rag/.env        # add your GEMINI_API_KEY
python -m rag.ingest                # fetch + chunk (add --programs data/programs.csv once Person 1 ships it)
python -m rag.index                 # embed + build the hybrid index
python -m rag.eval.run_eval         # metrics -> rag/eval/results.md and results.json
python -m pytest rag/tests          # offline tests, no key needed
```

Quick check in Python:

```python
from rag import get_assistant
ans = get_assistant().ask("Can I work in Canada after my master's?", country="Canada")
print(ans.answer)
for c in ans.citations:
    print(c.n, c.url)
```

If a source page fails to fetch (moved, blocked or needs JavaScript), it is listed in `rag/store/ingest_report.json`; fix the URL in `sources.yaml` and re-run.

## Evaluation

`run_eval` reports an ablation table for the report:

| Metric | Meaning |
| --- | --- |
| Hit@5, MRR@5 for `bm25`, `dense`, `hybrid`, `hybrid+rerank` | Does a gold official page appear in the top 5, and how high |
| Answered rate | Answerable questions that got an answer |
| Correct abstention | Out-of-scope questions where the assistant refused |
| Faithfulness | Share of claims supported by the cited chunks (LLM judge) |
| Uncited sentences | Factual sentences without a citation |

Use `--skip-generation` for retrieval-only metrics (one embedding call). Questions whose gold page failed to ingest are skipped and listed, so the scores stay fair.

## Settings (`rag/.env`)

`LLM_MODEL` (default `gemini-2.5-flash`) and `EMBED_MODEL` (default `gemini-embedding-001`) are configurable in case Google renames a model. `LLM_RPM` paces calls for the free tier. `RAG_RERANKER=cross-encoder` switches to a local reranker after `pip install sentence-transformers`.
