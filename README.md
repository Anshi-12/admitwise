# AdmitWise — AI-Powered University Recommender

**CMPE 256 | San José State University | Fall 2026**

AdmitWise is an integrated decision-support platform for international students exploring graduate programs. It combines knowledge-based filtering, hybrid recommendation, time-series cost forecasting, and retrieval-augmented generation (RAG), and exposes them to AI assistants through a Model Context Protocol (MCP) server, to help students discover suitable programs, compare projected expenses, and find source-cited answers to study-abroad questions.

## Final Demo Video

[![Watch the AdmitWise final demonstration](https://img.youtube.com/vi/qmiYYpcRgVA/hqdefault.jpg)](https://youtu.be/qmiYYpcRgVA)

**[Watch the full project demonstration on YouTube](https://youtu.be/qmiYYpcRgVA)**

The demonstration covers the high-level architecture, student profile, knowledge-based filtering, personalized recommendations, projected education costs, RAG assistant, and recommendation evaluation.

## Key Features

- **Personalized student profile:** Collects academic qualifications, field of study, preferred destinations, annual budget, and research interests.
- **Knowledge-based filtering:** Identifies eligible programs, explains exclusions, and provides suggestions for relaxing constraints when applicable.
- **Hybrid recommendations:** Combines collaborative filtering, MiniLM-based content similarity, and affordability scoring to produce explainable Reach, Match, and Safety recommendations.
- **Cost forecasting:** Projects tuition and living expenses using historical World Bank inflation and exchange-rate data, with estimates in USD and INR and 80% forecast ranges.
- **RAG assistant:** Combines BM25, dense retrieval, reciprocal rank fusion, reranking, and Gemini to answer questions with source citations and abstain when evidence is insufficient.
- **MCP server:** Exposes AdmitWise as four tools (`list_programs`, `recommend_programs`, `forecast_cost`, `ask_visa_question`) that Claude Desktop or any MCP client can call, using the same code as the app.
- **Evaluation dashboard:** Compares recommendation approaches, catalog coverage, diversity, popularity exposure, and available forecasting and RAG evaluation results.

## High-Level System Architecture

```mermaid
flowchart TD
    U[Student profile] --> F[Knowledge-based filter]
    P[University program dataset] --> F
    W[World Bank economic data] --> T[Time-series forecasting]
    P --> T
    T --> F
    F --> H[Hybrid recommendation engine]
    U --> H
    P --> H
    T --> H
    CF[Collaborative filtering] --> H
    CB[Content-based filtering] --> H
    A[Affordability scoring] --> H
    H --> S[Ranked shortlist and score breakdown]
    S --> D[Program detail and projected costs]
    T --> D
    G[Government and program web pages] --> I[Document ingestion and indexing]
    I --> R[BM25 and dense retrieval]
    Q[Student question] --> R
    R --> RR[Fusion and reranking]
    RR --> L[Gemini answer generation]
    L --> C[Cited response or abstention]
    S --> UI[Streamlit application]
    D --> UI
    C --> UI
    S --> M[MCP server]
    D --> M
    C --> M
    M --> AI[AI assistants via MCP]
```

## Data Sources

| Dataset | Description |
| --- | --- |
| University programs | 20 graduate programs across the United States, Canada, United Kingdom, Germany, and Australia |
| Academic fields | Computer Science, Data Science, Cybersecurity, and Business |
| Tuition and living expenses | Source-linked tuition figures from university and third-party listings, and published living-cost estimates |
| Economic indicators | World Bank historical inflation and exchange-rate series, from 2000 onward |
| RAG knowledge base | Government visa and post-study-work pages, together with program URLs from the university dataset |
| Recommendation experiment | 300 generated applicant profiles and 3,000 generated admission-outcome records |

See the [data documentation](data/README.md) for the source fields, cost assumptions, and filtering rules. The admission dataset supports prototype evaluation; scores are not validated real-world admission probabilities.

## Recommendation Methodology

The knowledge-based filter first selects candidate programs according to the student's constraints. The hybrid recommender then combines the following components:

| Component | Weight | Purpose |
| --- | ---: | --- |
| Collaborative filtering | 55% | Estimates admission fit from similar applicant profiles |
| Content-based filtering | 35% | Matches student interests with program descriptions using semantic embeddings |
| Affordability | 10% | Scores programs against the student's budget and projected costs |

**Hybrid score = 0.55 × collaborative score + 0.35 × content score + 0.10 × affordability score**

An optional popularity penalty helps reduce overexposure to frequently applied-to programs. The app displays the score breakdown alongside recommendations for transparency.

## Forecasting Methodology

The forecasting module backtests naive, drift, long-run mean, damped Holt exponential smoothing, and ARIMA candidates for inflation and exchange-rate series. Models are selected using historical forecast errors and refitted to the available data. Program costs are projected from base-year tuition and living expenses using forecast inflation; projected currency rates support conversion to INR.

See [forecasting documentation](forecasting/README.md) for model selection, assumptions, and generated outputs.

## RAG Pipeline

1. Fetch and extract relevant government and program documents.
2. Split text into heading-aware chunks and construct BM25 and Gemini embedding indexes.
3. Retrieve relevant passages using keyword and semantic search.
4. Combine results using reciprocal rank fusion and rerank the candidates.
5. Generate a source-cited response with Gemini, or abstain when the evidence is insufficient.

See [RAG documentation](rag/README.md) for source configuration, model settings, cache behavior, and retrieval and generation evaluation.

## Experimental Recommendation Results

The offline evaluation compared five approaches on 49 eligible held-out student profiles.

| Model | Precision@5 | NDCG@5 | Coverage | Diversity | Popularity exposure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tuition-only baseline | 0.4327 | 0.7907 | 0.65 | 0.4646 | 0.3605 |
| Collaborative filtering | **0.4490** | **0.8663** | 0.70 | 0.4830 | 0.4095 |
| Content-based filtering | 0.4204 | 0.8529 | 0.70 | 0.4952 | 0.3891 |
| Hybrid | 0.4204 | 0.8428 | 0.70 | 0.4810 | 0.3850 |
| Adjusted hybrid | 0.4245 | 0.8476 | 0.70 | 0.4769 | 0.3687 |

**Key findings:**

- The adjusted hybrid achieved approximately **7.2% higher NDCG@5** than the tuition-only baseline.
- Popularity exposure decreased by approximately **4.23%** relative to the original hybrid, while retaining **70% catalog coverage**.
- Collaborative filtering achieved the highest Precision@5 and NDCG@5 in this experiment; the adjusted hybrid offers a different relevance–popularity trade-off.
- The recommender module reports 13 passing automated tests.

Results are from the documented offline experiment, not production admission validation. See [recommender documentation](recommender/README.md) for evaluation details and limitations.

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Application | Python, Streamlit |
| Data and recommendation | pandas, collaborative filtering, MiniLM sentence embeddings, hybrid scoring |
| Forecasting | World Bank API, time-series backtesting, Holt and ARIMA models |
| RAG | BM25, Gemini embeddings, reciprocal rank fusion, reranking, Gemini LLM |
| Tool access | Model Context Protocol (MCP Python SDK, stdio) |
| Testing | pytest |

## Repository Structure

```text
admitwise/
├── app/            # Streamlit pages, demo configuration, integration
├── data/           # University dataset and knowledge-based filter
├── forecasting/    # Economic forecasts and projected program costs
├── recommender/    # Collaborative, content-based and hybrid ranking
├── rag/            # Document ingestion, retrieval, answers and evaluation
├── mcp_server/     # MCP server exposing AdmitWise as tools
└── README.md       # Project overview and final demonstration
```

Module documentation: [Data](data/README.md) · [Forecasting](forecasting/README.md) · [Recommender](recommender/README.md) · [RAG](rag/README.md) · [App](app/README.md) · [MCP server](mcp_server/README.md) · [Integration contract](app/INTEGRATION.md)

## Installation and Execution

Run the following from the repository root. Python, internet access for data downloads and document ingestion, and a valid Gemini API key are required for the full pipeline.

### 1. Clone and install dependencies

```bash
git clone https://github.com/Anshi-12/admitwise.git
cd admitwise
python3 -m venv .venv
source .venv/bin/activate
pip install -r app/requirements.txt -r forecasting/requirements.txt -r recommender/requirements.txt
```

On Windows, activate the environment using `.venv\Scripts\activate` instead.

### 2. Configure the Gemini API key

```bash
cp rag/.env.example rag/.env
```

On Windows, use `copy rag\.env.example rag\.env`.

Edit `rag/.env` and set `GEMINI_API_KEY` to your own key. Do not commit API keys or local environment files.

### 3. Prepare forecasts and recommendation data

```bash
python -m forecasting.run
python -m recommender.data.generate_data
python -m recommender.models.hybrid
python -m recommender.evaluation
```

The recommender data generation uses the program catalog at `data/programs.csv`. See the module READMEs for rebuilding data and interpreting outputs.

### 4. Build the RAG knowledge base

```bash
python -m rag.ingest --programs data/programs.csv
python -m rag.index
```

Optional: run the RAG evaluation and pre-cache demonstration questions.

```bash
python -m rag.eval.run_eval
python -m rag.warm_cache
```

RAG calls require API quota and source pages to be reachable. Failed source fetches are recorded in the ingestion report.

### 5. Launch the application

```bash
python -m streamlit run app/main.py
```

Open <http://localhost:8501> in your browser.

### 6. Optional: run the MCP server

```bash
pip install -r mcp_server/requirements.txt
python -m mcp_server.demo_client
```

The demo client starts the server over stdio, lists its tools and calls them. To use AdmitWise from Claude Desktop, see the [MCP server documentation](mcp_server/README.md).

## Application Walkthrough

| Page | Functionality |
| --- | --- |
| Overview | Project introduction and system techniques |
| Your profile | Enter student details or load the demo profile |
| Shortlist | Filtered candidates, ranked recommendations, tiers and score breakdowns |
| Program detail | Program information and projected education costs |
| Ask AdmitWise | Source-cited answers and optional retrieval steps |
| Evaluation | Available recommendation, forecasting and RAG metrics |

To reproduce the demonstration, enable **Demo mode** and select **Load demo student**. Cached questions can be answered without additional generation calls; uncached questions may require live API access.

## Automated Tests

Run the offline test suites from the repository root:

```bash
python -m pytest data/tests forecasting/tests rag/tests app/tests recommender/tests mcp_server/tests
```

## Limitations and Future Work

- Expand the program catalog and collect additional verified admissions information to validate admission-fit scores.
- Improve missing eligibility and ranking metadata; prototype GPA assumptions are not official requirements.
- Refine cost estimates using institution-specific tuition trends rather than assuming costs follow consumer inflation.
- Continue improving source coverage, retrieval quality, and evaluation of generated answers.

## Development Workflow

Work on a separate branch and open a pull request into `main`. Do not push directly to `main`.

---

*AdmitWise is an academic prototype developed for CMPE 256 at San José State University. Recommendations, forecasts, and cited answers are intended for educational decision support, not guarantees of admission, future costs, or immigration eligibility.*
