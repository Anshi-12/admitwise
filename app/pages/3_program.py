import plotly.graph_objects as go
import streamlit as st

from lib import theme
from lib.integrations import get_shortlist, load_forecasts, load_programs, program_lookup
from lib.profile import load_profile
from lib.ui import assistant, citations_block, waiting

st.title("Program detail")

programs = load_programs()
if programs.data is None:
    waiting(programs.problems)
    st.stop()

lookup = program_lookup(programs.data)
profile = st.session_state.get("profile") or load_profile()
ids = list(lookup)
default = st.session_state.get("selected_program")
pid = st.selectbox(
    "Program", ids, index=ids.index(default) if default in ids else 0,
    format_func=lambda i: f"{lookup[i]['program_name']} · {lookup[i]['university']} ({lookup[i]['country']})",
)
st.session_state.selected_program = pid
prog = lookup[pid]

entry = None
if profile is not None:
    sl = get_shortlist(profile.to_dict())
    entry = next((s for s in (sl.data or []) if str(s.get("program_id")) == pid), None)

st.subheader(f"{prog['program_name']}")
st.markdown(f"{prog['university']} · {prog['country']} · {prog.get('field', '')}")
if prog.get("url"):
    st.markdown(f"[Official program page]({prog['url']})")

metric_cols = [("tuition_usd", "Tuition / year (USD)"), ("living_cost_usd", "Living cost / year (USD)"),
               ("min_gpa", "Min GPA"), ("english_min", "English minimum")]
shown = [(k, label) for k, label in metric_cols if k in prog and str(prog[k]) not in ("", "nan")]
if shown or entry:
    cols = st.columns(len(shown) + (1 if entry else 0))
    for col, (k, label) in zip(cols, shown):
        v = prog[k]
        col.metric(label, f"{v:,.0f}" if isinstance(v, (int, float)) and v > 100 else v)
    if entry:
        cols[-1].metric("Tier", entry.get("tier", "").title(), f"score {entry.get('score', 0):.2f}")

# ---- Forecasts (Person 1) ---------------------------------------------------
TITLES = {"total_cost_usd": "Projected yearly cost (USD)", "total_cost_inr": "Projected yearly cost (INR)",
          "inflation_pct": "Consumer price inflation (% per year)", "fx_inr_per_local": "Rupees per unit of local currency"}


def forecast_chart(d, metric: str, key: str) -> None:
    d = d.sort_values("year")
    hist, fut = d[d["kind"] == "history"], d[d["kind"] != "history"]
    fig = go.Figure()
    if not fut.empty and fut["low"].notna().any():
        fig.add_trace(go.Scatter(x=list(fut["year"]) + list(fut["year"])[::-1],
                                 y=list(fut["high"]) + list(fut["low"])[::-1], fill="toself", mode="lines",
                                 fillcolor=theme.BAND, line=dict(width=0), name="80% range", hoverinfo="skip"))
    if not hist.empty:
        fig.add_trace(go.Scatter(x=hist["year"], y=hist["value"], mode="lines+markers",
                                 name="actual" if len(hist) > 1 else "today", line=dict(color=theme.NAVY),
                                 marker=dict(size=7 if len(hist) > 1 else 11)))
    if not fut.empty:
        fx = list(hist["year"].tail(1)) + list(fut["year"])
        fy = list(hist["value"].tail(1)) + list(fut["value"])
        fig.add_trace(go.Scatter(x=fx, y=fy, mode="lines+markers", name="forecast",
                                 line=dict(color=theme.EMERALD, dash="dash")))
    theme.plot_layout(fig, height=290, title=TITLES.get(metric, metric.replace("_", " ")))
    fig.update_xaxes(dtick=1 if d["year"].nunique() <= 6 else None)
    st.plotly_chart(fig, key=key)


st.markdown("#### What it will cost")
fc = load_forecasts()
if fc.data is None:
    waiting(fc.problems)
else:
    df = fc.data
    prog_rows = df[df["program_id"] == pid]
    if prog_rows.empty:
        st.caption("No cost projection for this program yet.")
    else:
        cols = st.columns(2)
        for col, metric in zip(cols, ["total_cost_usd", "total_cost_inr"]):
            d = prog_rows[prog_rows["metric"] == metric]
            if not d.empty:
                with col:
                    forecast_chart(d, metric, f"p-{metric}")
        st.caption("Tuition and living costs grow with the country's forecast inflation and are converted at "
                   "forecast exchange rates (World Bank data). The band is an 80% range.")
    ctry = df[(df["program_id"] == "") & (df["country"] == prog["country"])]
    if not ctry.empty:
        st.markdown(f"#### {prog['country']}: inflation and the rupee")
        cols = st.columns(2)
        for col, metric in zip(cols, ["inflation_pct", "fx_inr_per_local"]):
            d = ctry[ctry["metric"] == metric]
            if not d.empty:
                with col:
                    forecast_chart(d, metric, f"c-{metric}")

# ---- Why this program? (RAG) -------------------------------------------------
st.markdown("#### Why this program?")
if profile is None:
    st.caption("Save your profile to get a personal explanation.")
elif st.button("Explain this recommendation", type="primary"):
    a = assistant()
    if a:
        with st.spinner("Reading the program page and official visa sources..."):
            ans = a.explain(prog, profile.to_dict(), entry)
        st.write(ans.answer)
        citations_block(ans)

if st.button(f"Ask about studying and working in {prog['country']}"):
    st.session_state.assistant_country = prog["country"]
    st.switch_page("pages/4_assistant.py")
