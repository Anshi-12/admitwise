import streamlit as st

from lib import theme

st.markdown(
    """<div class="aw-hero"><h1>AdmitWise</h1>
    <p>Find the graduate programs that fit you, see what they will really cost, and get cited answers
    about studying and working abroad.</p></div>""",
    unsafe_allow_html=True,
)

steps = [
    (theme.NAVY, "Tell us about you", "Field, scores, budget, countries and interests. Takes about a minute."),
    (theme.OCEAN, "Get a ranked shortlist", "Programs sorted into reach, match and safety, with projected costs in USD and INR."),
    (theme.EMERALD, "Ask anything", "Visa and post-study work questions answered from official government pages, with citations."),
]
for col, (i, (color, head, body)) in zip(st.columns(3), enumerate(steps, 1)):
    col.markdown(
        f'<div class="aw-step"><span class="n" style="background:{color}">{i}</span>'
        f"<h4 style='margin:4px 0 6px 0'>{head}</h4><div>{body}</div></div>",
        unsafe_allow_html=True,
    )

st.markdown("#### How it works")
st.markdown(
    """
| Stage | Technique | Owner |
| --- | --- | --- |
| Rule out programs over budget, below your GPA, outside your field or countries | Knowledge-based filtering | Person 1 |
| Forecast inflation and rupee exchange rates, project each program's cost | Time-series forecasting (World Bank data) | Person 1 |
| Estimate admission chances from similar students | Collaborative filtering | Shanila |
| Match interests to program descriptions | Content-based filtering | Shanila |
| Combine into reach / match / safety tiers | Hybrid ranking | Shanila |
| Answer questions from official sources | RAG: hybrid retrieval (BM25 + embeddings), reranking, cited answers | Anshita |
| Let AI assistants use all of the above | MCP server: recommend, forecast cost, ask visa question | Anshita |
"""
)
if st.button("Start with your profile", type="primary"):
    st.switch_page("pages/1_profile.py")
