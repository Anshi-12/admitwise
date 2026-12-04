"""Shared Streamlit helpers."""
from __future__ import annotations

import streamlit as st

from . import REPO_ROOT  # noqa: F401  (puts repo root on sys.path)


def demo_mode() -> bool:
    return bool(st.session_state.get("demo_mode", False))


@st.cache_resource(show_spinner="Loading the knowledge base...")
def _assistant():
    from rag.answer import Assistant

    return Assistant(use_cache=False)


def assistant():
    """Return the RAG assistant, or None with a friendly message if the index isn't built."""
    try:
        a = _assistant()
    except FileNotFoundError:
        st.warning("The knowledge base isn't built yet. Run `python -m rag.ingest` and `python -m rag.index`.")
        return None
    except RuntimeError as e:
        st.warning(str(e))
        return None
    a.use_cache = demo_mode()
    return a


def waiting(problems: list[str]) -> None:
    for p in problems:
        st.info(p, icon=":material/hourglass_top:")


def citations_block(ans) -> None:
    if not ans.citations:
        return
    with st.expander(f"Sources ({len(ans.citations)})", expanded=False):
        for c in ans.citations:
            st.markdown(f"**[{c.n}] [{c.title}]({c.url})**  \n{c.snippet}...")


def retrieval_block(ans) -> None:
    import pandas as pd

    if not ans.retrieved:
        return
    df = pd.DataFrame(ans.retrieved)[["rank", "stage", "score", "title", "heading"]]
    st.caption("Chunks retrieved (hybrid BM25 + embeddings, then reranked) and passed to the model")
    st.dataframe(df, hide_index=True, width="stretch")
