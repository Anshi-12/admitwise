import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import REPO_ROOT
from lib import theme
from lib.integrations import load_forecast_backtest, load_reco_eval
from lib.ui import waiting

st.title("Evaluation")

# ---- RAG (Person 3) --------------------------------------------------------
st.subheader("RAG assistant")
res_file = REPO_ROOT / "rag" / "eval" / "results.json"
if not res_file.exists():
    st.info("Run `python -m rag.eval.run_eval` to generate these results.")
else:
    r = json.loads(res_file.read_text(encoding="utf-8"))
    ret = pd.DataFrame(r["retrieval"]).T.reset_index().rename(columns={"index": "method"})
    st.caption(f"Retrieval on {int(ret['n'].max())} questions with known source pages · top {r['k']} chunks · "
               f"{r['n_chunks']} chunks indexed")
    fig = go.Figure()
    fig.add_bar(x=ret["method"], y=ret["hit@k"], name=f"Hit@{r['k']}", marker_color=theme.NAVY,
                text=ret["hit@k"].map("{:.2f}".format), textposition="outside")
    fig.add_bar(x=ret["method"], y=ret["mrr@k"], name=f"MRR@{r['k']}", marker_color=theme.OCEAN,
                text=ret["mrr@k"].map("{:.2f}".format), textposition="outside")
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.1], title="score"), height=360,
                      margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig)

    if g := r.get("generation"):
        c = st.columns(4)
        c[0].metric("Answered", f"{g['answered_rate']:.0%}", help="Answerable questions that got an answer")
        c[1].metric("Correct abstention", f"{g['correct_abstention_rate']:.0%}",
                    help="Out-of-scope questions where the assistant refused to guess")
        c[2].metric("Faithfulness", f"{g['faithfulness']:.0%}" if g["faithfulness"] is not None else "n/a",
                    help="Share of claims supported by the cited sources (LLM judge)")
        c[3].metric("Avg. latency", f"{g['avg_latency_s']} s")
        with st.expander("Per-question results"):
            st.dataframe(pd.DataFrame(g["rows"])[["id", "abstained", "uncited_sentences", "latency_s", "answer"]],
                         hide_index=True)

# ---- Recommender (Shanila) -------------------------------------------------
st.subheader("Recommender")
reco = load_reco_eval()
if reco.data is None:
    waiting(reco.problems)
else:
    data = reco.data
    st.caption(f"From `{Path(reco.source).relative_to(REPO_ROOT) if Path(reco.source).is_absolute() else reco.source}`" + (f" · {data.get('data_type')} data, {data.get('evaluated_students')} students evaluated"
                                         if isinstance(data, dict) and data.get("data_type") else ""))
    if isinstance(data, dict) and isinstance(data.get("metrics"), list):
        mdf = pd.DataFrame(data["metrics"])
        name_col = "Model" if "Model" in mdf.columns else mdf.columns[0]
        show = [c for c in ("Precision@5", "NDCG@5", "Coverage", "Diversity") if c in mdf.columns]
        rfig = go.Figure()
        palette = theme.SERIES
        for i, col in enumerate(show):
            rfig.add_bar(x=mdf[name_col], y=mdf[col], name=col, marker_color=palette[i % 4],
                         text=mdf[col].map("{:.2f}".format), textposition="outside")
        rfig.update_layout(barmode="group", yaxis=dict(range=[0, 1.1], title="score"), height=380,
                           margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(rfig, key="reco-metrics")
        st.dataframe(mdf.round(3), hide_index=True)
    elif isinstance(data, dict) and all(isinstance(v, dict) for v in data.values()):
        st.dataframe(pd.DataFrame(data).T)
    else:
        st.json(data)

# ---- Forecasting (Person 1) ---------------------------------------------------
st.subheader("Forecasting")
bt = load_forecast_backtest()
if bt.data is None:
    waiting(bt.problems)
else:
    series = bt.data.get("series", {})
    rows = []
    for key, r in series.items():
        name, country = key.split(":")
        rows.append({"Series": "Inflation (%)" if name == "inflation_pct" else "Exchange rate (per USD)",
                     "Country": country, "Model chosen": r["chosen"], "Metric": r["metric"],
                     "Backtest error": r["error"], "Naive error": r["naive_error"],
                     "Better than naive": f"{r['improvement_vs_naive_pct']:+.0f}%"
                     if r.get("improvement_vs_naive_pct") is not None else "n/a",
                     "Data through": r["last_actual_year"]})
    st.caption(f"One-step-ahead rolling backtest on World Bank data · costs projected from {bt.data.get('base_year')} "
               f"to the {bt.data.get('enroll_year')} enrollment year · {int(bt.data.get('interval', 0.8) * 100)}% ranges")
    if rows:
        fdf = pd.DataFrame(rows)
        for col, (name, grp) in zip(st.columns(2), fdf.groupby("Series", sort=False)):
            ffig = go.Figure()
            ffig.add_bar(x=grp["Country"], y=grp["Backtest error"], name="chosen model", marker_color=theme.OCEAN)
            ffig.add_bar(x=grp["Country"], y=grp["Naive error"], name="naive baseline", marker_color=theme.MIST,
                         marker_line_color=theme.SLATE, marker_line_width=1)
            theme.plot_layout(ffig, height=300, title=f"{name}: {grp['Metric'].iloc[0]} (lower is better)")
            ffig.update_layout(barmode="group")
            with col:
                st.plotly_chart(ffig, key=f"fc-bt-{name}")
        st.dataframe(fdf, hide_index=True)
