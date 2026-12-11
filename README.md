# AdmitWise

AI-powered university recommender for international students: hybrid recommendation (knowledge-based, collaborative, content-based), time-series cost and admission forecasts, and a RAG assistant that answers visa and admission questions with cited sources. CMPE 256, SJSU.

## Structure
| Folder | Owner | Contents |
| --- | --- | --- |
| `data/`, `forecasting/` | Person 1 | Program table, knowledge-based filter, forecasts |
| `recommender/` | Shanila | CF, content-based, hybrid ranker, evaluation |
| `rag/`, `app/`, `mcp_server/` | Anshita | RAG assistant, Streamlit app, MCP server |

## Workflow
Work on your own branch, then open a pull request into `main`. Never push directly to `main`.

## Run everything

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r app/requirements.txt -r forecasting/requirements.txt -r recommender/requirements.txt
copy rag\.env.example rag\.env                           # add your GEMINI_API_KEY

python -m forecasting.run        # World Bank data -> inflation, exchange-rate and program cost forecasts
python -m rag.ingest             # official visa pages -> chunks
python -m rag.index              # BM25 + embedding index
streamlit run app/main.py

pip install -r mcp_server/requirements.txt
python -m mcp_server.demo_client # AdmitWise as MCP tools (see mcp_server/README.md)
```

Tests (offline): `python -m pytest data/tests forecasting/tests rag/tests app/tests recommender/tests mcp_server/tests`
