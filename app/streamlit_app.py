"""
PaperCrew - Streamlit UI
Entry point: streamlit run app/streamlit_app.py

Renders a query box and displays the Research Intelligence Brief
produced by the CrewAI pipeline (scout -> contradiction -> critic ->
gap_finder -> trend agents).
"""

import os
import sys
import streamlit as st

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# On Streamlit Community Cloud, secrets are set via the dashboard/
# secrets.toml rather than a .env file. Mirror them into os.environ
# here, before importing anything that reads config at import time, so
# a single codebase works both locally (.env) and deployed (st.secrets).
# Locally there's usually no secrets.toml at all, and st.secrets raises
# rather than just being empty in that case -- so guard the whole check.
try:
    for _key in ("HF_API_TOKEN", "PAPERCREW_HF_MODEL"):
        if _key in st.secrets:
            os.environ[_key] = st.secrets[_key]
except Exception:
    pass  # no secrets.toml present (expected for local .env-based runs)

from src.agents.crew import run_papercrew
from src.utils.config import CORPUS_NAME

st.set_page_config(page_title="PaperCrew", layout="wide")

st.title("PaperCrew")
st.caption(f"Research Intelligence Brief generator — corpus: {CORPUS_NAME}")

with st.expander("About this project", expanded=False):
    st.markdown(
        """
PaperCrew is a **multi-agent research intelligence system**, not another
semantic-search-and-summarize tool. A crew of five specialized agents
processes each query: a **Scout** retrieves relevant papers, a
**Contradiction Analyst** flags genuine disagreements between papers, a
**Methodology Critic** scores each paper against a fixed rubric, a
**Gap Finder** proposes an under-explored research direction from the
embedding geometry, and a **Trend Forecaster** reads whether the topic
is rising or plateauing over time. The result is assembled into a
single Research Intelligence Brief below.
"""
    )

# Pre-filled example queries so a visitor can try the app with one
# click instead of typing — see roadmap notes on why this matters for
# a skimming reviewer.
EXAMPLE_QUERIES = [
    "efficiency tradeoffs in retrieval-augmented generation",
    "multi-agent LLM orchestration",
    "long-context reasoning limitations in LLMs",
]

if "query_input" not in st.session_state:
    st.session_state.query_input = ""

st.write("Try an example:")
example_cols = st.columns(len(EXAMPLE_QUERIES))
for col, example in zip(example_cols, EXAMPLE_QUERIES):
    if col.button(example, use_container_width=True):
        st.session_state.query_input = example

query = st.text_input(
    "Enter a research question or topic",
    key="query_input",
    placeholder="e.g. efficiency tradeoffs in retrieval-augmented generation",
)

run_button = st.button("Generate Brief", type="primary", disabled=not query)

if run_button:
    with st.spinner("Running agent crew..."):
        brief = run_papercrew(query)

    st.subheader("Consensus View")
    st.write(brief.consensus_summary)

    st.subheader("Flagged Contradictions")
    if brief.contradictions:
        for c in brief.contradictions:
            with st.expander(f"{c.topic}"):
                for stance in c.stances:
                    st.markdown(f"- **{stance.paper_title}**: {stance.claim}")
    else:
        st.write("No significant contradictions found across retrieved papers.")

    st.subheader("Methodology Critique")
    for review in brief.methodology_reviews:
        st.markdown(f"**{review.paper_title}** — score: {review.score}/5")
        st.caption(review.justification)

    st.subheader("Identified Research Gap")
    st.info(brief.research_gap)
    if brief.gap_chart is not None:
        with st.expander("View clustering evidence behind this gap"):
            st.pyplot(brief.gap_chart)
            st.caption(
                "Highlighted clusters (crimson / royalblue) are the two "
                "topically adjacent-but-distinct groups whose sparse "
                "boundary produced the gap statement above."
            )

    st.subheader("Trend Read")
    st.write(brief.trend_summary)
    if brief.trend_chart is not None:
        st.pyplot(brief.trend_chart)

    with st.expander("Retrieved papers used for this brief"):
        for p in brief.retrieved_papers:
            st.markdown(f"- **{p.title}** ({p.year}) — {p.url}")
else:
    st.write("Enter a query above and click Generate Brief to run the agent crew.")
