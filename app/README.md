# app/ — AdmitWise demo app (Person 3)

Streamlit app that ties every module together:

| Page | Shows | Data from |
| --- | --- | --- |
| Overview | The pipeline and the course technique behind each stage | — |
| Your profile | Questionnaire; saves `app/data/profile.json` | the student |
| Shortlist | Reach / match / safety cards with a score breakdown per technique | Shanila (`recommender.rank`) + Person 1 (`programs.csv`) |
| Program detail | Program facts, cost and trend forecast charts, "Why this program?" | Person 1 (`forecasts.csv`) + RAG `explain()` |
| Ask AdmitWise | Chat with cited answers from official pages; optional retrieval-steps table | RAG `ask()` |
| Evaluation | RAG ablation chart and metrics; recommender metrics | `rag/eval/results.json` + `recommender/output/eval.json` |

Pages whose teammate data isn't there yet show what they're waiting for instead of failing. The file formats are in [INTEGRATION.md](INTEGRATION.md).

## Run

From the repo root, after building the RAG index (see `rag/README.md`):

```bash
streamlit run app/main.py
python -m pytest app/tests        # offline smoke test of every page
```

## Recording the demo

1. `python -m rag.warm_cache` runs the questions in `app/demo_questions.txt` once and stores the real answers.
2. In the app, turn on **Demo mode** in the sidebar, then click **Load demo student** on the profile page.
3. Follow the pages top to bottom: profile → shortlist → program detail → ask → evaluation.
4. Set the browser zoom to about 125% before recording.

With demo mode on, cached questions answer instantly and don't use API quota. New questions still go to the live model.
