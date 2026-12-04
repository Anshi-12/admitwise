"""AdmitWise app.  Run from the repo root:  streamlit run app/main.py"""
import streamlit as st

import lib  # noqa: F401  (adds the repo root to sys.path)

st.set_page_config(page_title="AdmitWise", page_icon=":material/school:", layout="wide")

from lib import theme  # noqa: E402

theme.apply()

pages = [
    st.Page("pages/0_overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("pages/1_profile.py", title="Your profile", icon=":material/person:"),
    st.Page("pages/2_shortlist.py", title="Shortlist", icon=":material/format_list_numbered:"),
    st.Page("pages/3_program.py", title="Program detail", icon=":material/insights:"),
    st.Page("pages/4_assistant.py", title="Ask AdmitWise", icon=":material/forum:"),
    st.Page("pages/5_evaluation.py", title="Evaluation", icon=":material/fact_check:"),
]

with st.sidebar:
    st.markdown("### AdmitWise")
    st.toggle(
        "Demo mode",
        key="demo_mode",
        help="Serve repeated questions from the answer cache so the recorded demo is instant. "
        "Warm it first with `python -m rag.warm_cache`.",
    )

st.navigation(pages).run()
