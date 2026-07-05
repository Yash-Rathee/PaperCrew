"""
Publication-year trend chart.

Takes a {year: count} dict (built in trend_agent from the retrieved
papers) and returns a matplotlib Figure the Streamlit UI can render
directly via st.pyplot(). Kept separate from trend_agent.py so the
plotting logic is testable without needing an LLM call.
"""

from typing import Dict

import matplotlib.figure
import matplotlib.pyplot as plt


def compute_year_trend(year_counts: Dict[int, int]) -> matplotlib.figure.Figure:
    years = sorted(year_counts.keys())
    counts = [year_counts[y] for y in years]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(years, counts, marker="o")
    ax.set_xlabel("Year")
    ax.set_ylabel("Papers retrieved")
    ax.set_title("Publication trend for this query")
    ax.set_xticks(years)
    fig.tight_layout()

    return fig