# AdmitWise MCP server

Exposes AdmitWise as [Model Context Protocol](https://modelcontextprotocol.io) tools, so an AI
assistant (Claude Desktop, an IDE agent, another app) can use the recommender, the cost forecasts
and the visa assistant directly. Each tool calls the same code the Streamlit app uses, so an
agent gets the same answers a student sees in the UI.

| Tool | What it does | Built on |
| --- | --- | --- |
| `list_programs` | The 20 real programs, with current and forecast yearly cost | `data/programs.csv`, `forecasting/output` |
| `recommend_programs` | Hard constraints, then hybrid ranking into reach / match / safety | `data/knowledge_filter.py`, `recommender/models/hybrid.py` |
| `forecast_cost` | 2027–28 cost in USD and INR with 80% intervals | `forecasting/` (World Bank inflation + FX) |
| `ask_visa_question` | Cited answer from official visa pages, or an abstention | `rag/` (BM25 + Gemini embeddings, RRF, rerank, grounding check) |

## Run

```powershell
pip install -r mcp_server/requirements.txt
python -m mcp_server.demo_client      # starts the server over stdio and calls every tool
pytest mcp_server/tests
```

## Connect it to Claude Desktop

Claude Desktop → Settings → Developer → Edit Config, and add the `admitwise` entry from
`claude_desktop_config.example.json` (change the paths if your folder differs). Restart Claude
Desktop, then ask, for example: *"Use AdmitWise to recommend Computer Science master's programs for
me: GPA 9.3/10, IELTS 7.5, budget $140k a year, interested in AI security."*

The visa tool needs the RAG index (`python -m rag.ingest`, `python -m rag.index`) and a
`GEMINI_API_KEY` in `rag/.env`; answers already in the demo cache are served without a call.
