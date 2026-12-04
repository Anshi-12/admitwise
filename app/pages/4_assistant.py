import streamlit as st

from lib import APP_DIR
from lib.profile import COUNTRIES
from lib.ui import assistant, citations_block, demo_mode, retrieval_block

st.title("Ask AdmitWise")
st.caption("Answers come only from official government pages, with a citation on every fact. "
           "If the sources don't cover it, AdmitWise says so instead of guessing.")

a = assistant()
if a is None:
    st.stop()

opts = ["All countries"] + COUNTRIES
pre = st.session_state.get("assistant_country")
c1, c2 = st.columns([2, 1])
country = c1.selectbox("Country", opts, index=opts.index(pre) if pre in opts else 0)
show_steps = c2.toggle("Show retrieval steps", value=False)
country_f = None if country == "All countries" else country

if "chat" not in st.session_state:
    st.session_state.chat = []

# Suggested questions (same file the demo cache is warmed from)
demo_file = APP_DIR / "demo_questions.txt"
suggestions = []
if demo_file.exists():
    for line in demo_file.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            ctry, _, q = line.partition("|") if "|" in line else ("", "", line)
            if not country_f or ctry.strip() in ("", country_f):
                suggestions.append((ctry.strip() or None, q.strip()))
picked = None
if suggestions and not st.session_state.chat:
    st.markdown("**Try asking**")
    scols = st.columns(min(3, len(suggestions)))
    for i, (ctry, q) in enumerate(suggestions[:6]):
        if scols[i % len(scols)].button(q, key=f"sug-{i}"):
            picked = (ctry, q)

for turn in st.session_state.chat:
    with st.chat_message("user"):
        st.write(turn["q"])
    with st.chat_message("assistant"):
        st.write(turn["ans"].answer)
        citations_block(turn["ans"])
        if show_steps:
            retrieval_block(turn["ans"])

typed = st.chat_input("Ask about visas, work after graduation, or admissions...")
question, q_country = (typed, country_f) if typed else (picked[1], picked[0] or country_f) if picked else (None, None)

if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching official sources..."):
            ans = a.ask(question, country=q_country)
        st.write(ans.answer)
        citations_block(ans)
        if show_steps:
            retrieval_block(ans)
        if ans.from_cache and demo_mode():
            st.caption("Served from the demo cache")
    st.session_state.chat.append({"q": question, "ans": ans})

if st.session_state.chat and st.button("Clear chat"):
    st.session_state.chat = []
    st.rerun()
