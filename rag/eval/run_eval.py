"""Evaluate the RAG assistant.

Retrieval (no generation needed):
    Hit@k  - share of questions where a gold page appears in the top k chunks
    MRR@k  - mean of 1/rank of the first gold chunk
  compared across four methods (an ablation table for the report):
    bm25 | dense | hybrid (RRF) | hybrid + rerank

Generation (needs LLM calls):
    abstention accuracy  - unanswerable questions should get ABSTAIN, answerable ones should not
    faithfulness         - share of claims in each answer supported by its cited sources (LLM judge)
    citation coverage    - share of factual sentences that carry a citation

Usage:
    python -m rag.eval.run_eval                     # everything
    python -m rag.eval.run_eval --skip-generation   # retrieval metrics only (fast, ~1 embed call)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .. import config

QUESTIONS = Path(__file__).with_name("questions.jsonl")
JUDGE_SYSTEM = (
    "You check whether an answer is supported by its sources. Split the answer into atomic factual "
    "claims. For each claim decide if the provided sources explicitly support it. Return JSON."
)


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def is_gold(chunk: dict, gold: list[str]) -> bool:
    url = chunk.get("url", "").lower().split("://", 1)[-1].removeprefix("www.").rstrip("/")
    return any(url.startswith(g.lower().removeprefix("www.").rstrip("/")) for g in gold)


def retrieval_metrics(results: dict[str, list[list[dict]]], questions: list[dict], k: int) -> dict:
    out = {}
    for method, per_q in results.items():
        hits, rr = [], []
        for q, chunks in zip(questions, per_q):
            ranks = [i + 1 for i, c in enumerate(chunks[:k]) if is_gold(c, q["gold_urls"])]
            hits.append(1.0 if ranks else 0.0)
            rr.append(1.0 / ranks[0] if ranks else 0.0)
        n = max(len(hits), 1)
        out[method] = {"hit@k": round(sum(hits) / n, 3), "mrr@k": round(sum(rr) / n, 3), "n": len(hits)}
    return out


def judge_faithfulness(answer: str, cited_text: str) -> dict:
    from ..llm import generate_json

    prompt = (
        f"Sources:\n{cited_text}\n\nAnswer:\n{answer}\n\n"
        'Return {"claims": [{"claim": "...", "supported": true|false}]}'
    )
    try:
        data = generate_json(prompt, system=JUDGE_SYSTEM, max_tokens=900)
        claims = data.get("claims", [])
        sup = sum(1 for c in claims if c.get("supported"))
        return {"claims": len(claims), "supported": sup, "score": sup / len(claims) if claims else 1.0}
    except Exception as e:  # noqa: BLE001
        return {"claims": 0, "supported": 0, "score": None, "error": str(e)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--skip-generation", action="store_true")
    ap.add_argument("--no-rerank", action="store_true", help="skip the hybrid+rerank retrieval run")
    args = ap.parse_args(argv)

    from ..answer import Assistant
    from ..rerank import rerank

    assistant = Assistant(use_cache=False)
    index = assistant.index
    corpus_urls = {c.get("url", "") for c in index.chunks}

    questions = load_questions()
    answerable = [q for q in questions if not q.get("unanswerable")]
    # Only score questions whose gold page actually made it into the index.
    scorable = [q for q in answerable if any(is_gold({"url": u}, q["gold_urls"]) for u in corpus_urls)]
    skipped = [q["id"] for q in answerable if q not in scorable]
    print(f"{len(scorable)}/{len(answerable)} answerable questions have their gold page indexed"
          + (f" (skipped: {', '.join(skipped)})" if skipped else ""))

    # One batched embedding call for every query.
    qvecs = index.embedder.embed_queries([q["question"] for q in scorable]) if scorable else []

    runs: dict[str, list[list[dict]]] = {"bm25": [], "dense": [], "hybrid": []}
    if not args.no_rerank:
        runs["hybrid+rerank"] = []
    for q, v in zip(scorable, qvecs):
        f = {"country": q.get("country")}
        runs["bm25"].append([h.chunk for h in index.search_bm25(q["question"], args.k, **f)])
        runs["dense"].append([h.chunk for h in index.search_dense(q["question"], args.k, query_vec=v, **f)])
        hyb = index.search_hybrid(q["question"], k=config.CANDIDATES, query_vec=v, **f)
        runs["hybrid"].append([h.chunk for h in hyb[: args.k]])
        if "hybrid+rerank" in runs:
            runs["hybrid+rerank"].append([h.chunk for h in rerank(q["question"], hyb, top_k=args.k)])

    report: dict = {
        "k": args.k,
        "n_chunks": len(index.chunks),
        "skipped_questions": skipped,
        "retrieval": retrieval_metrics(runs, scorable, args.k),
    }

    if not args.skip_generation:
        rows = []
        for q in scorable + [q for q in questions if q.get("unanswerable")]:
            t0 = time.time()
            ans = assistant.ask(q["question"], country=q.get("country"))
            row = {"id": q["id"], "unanswerable": bool(q.get("unanswerable")), "abstained": ans.abstained,
                   "uncited_sentences": ans.uncited_sentences, "latency_s": round(time.time() - t0, 2),
                   "answer": ans.answer, "citations": [c.url for c in ans.citations]}
            if not ans.abstained:
                cited = "\n\n".join(f"[{c.n}] {c.snippet}" for c in ans.citations)
                # Judge against the full cited chunks, not just the snippet.
                cited = "\n\n".join(
                    f"[{i + 1}] {h['text']}" for i, h in enumerate(ans.retrieved)
                    if (i + 1) in {c.n for c in ans.citations}
                ) or cited
                row["faithfulness"] = judge_faithfulness(ans.answer, cited)
            rows.append(row)
            print(f"  {q['id']}: {'ABSTAIN' if ans.abstained else 'answered'}")
        ans_rows = [r for r in rows if not r["unanswerable"]]
        un_rows = [r for r in rows if r["unanswerable"]]
        faith = [r["faithfulness"]["score"] for r in rows if r.get("faithfulness", {}).get("score") is not None]
        report["generation"] = {
            "answered_rate": round(sum(not r["abstained"] for r in ans_rows) / max(len(ans_rows), 1), 3),
            "correct_abstention_rate": round(sum(r["abstained"] for r in un_rows) / max(len(un_rows), 1), 3),
            "faithfulness": round(sum(faith) / len(faith), 3) if faith else None,
            "avg_uncited_sentences": round(sum(r["uncited_sentences"] for r in ans_rows) / max(len(ans_rows), 1), 2),
            "avg_latency_s": round(sum(r["latency_s"] for r in rows) / max(len(rows), 1), 2),
            "rows": rows,
        }

    out_json = config.EVAL_DIR / "results.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (config.EVAL_DIR / "results.md").write_text(to_markdown(report), encoding="utf-8")
    print("\n" + to_markdown(report))
    print(f"Saved {out_json}")
    return 0


def to_markdown(r: dict) -> str:
    lines = [f"## Retrieval (k = {r['k']}, {r['n_chunks']} chunks indexed)", "",
             "| Method | Hit@k | MRR@k | Questions |", "| --- | --- | --- | --- |"]
    for m, v in r["retrieval"].items():
        lines.append(f"| {m} | {v['hit@k']:.3f} | {v['mrr@k']:.3f} | {v['n']} |")
    if g := r.get("generation"):
        lines += ["", "## Generation", "", "| Metric | Value |", "| --- | --- |",
                  f"| Answered (answerable questions) | {g['answered_rate']:.3f} |",
                  f"| Correct abstention (unanswerable questions) | {g['correct_abstention_rate']:.3f} |",
                  f"| Faithfulness (LLM judge) | {g['faithfulness'] if g['faithfulness'] is not None else 'n/a'} |",
                  f"| Avg. uncited sentences per answer | {g['avg_uncited_sentences']} |",
                  f"| Avg. latency (s) | {g['avg_latency_s']} |"]
    if r.get("skipped_questions"):
        lines += ["", f"Skipped (gold page not indexed): {', '.join(r['skipped_questions'])}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
