"""
Trend Forecaster Agent.

Buckets retrieved papers by publication year and looks at how paper
counts shift over time to give a lightweight read on whether interest
in a sub-topic is rising, plateauing, or declining. Degrades gracefully
on small/narrow result sets instead of throwing (see test_agents.py).

Depends on:
    src.analysis.trends.compute_year_trend(year_counts: dict) -> matplotlib.figure.Figure
    src.llm.clients.get_completion(prompt: str, system: str) -> str
    src.utils.schemas.RetrievedPaper
"""

from typing import List, Optional, Tuple

import matplotlib.figure

from src.analysis.trends import compute_year_trend
from src.llm.clients import get_completion
from src.utils.schemas import RetrievedPaper

SYSTEM_PROMPT = """You are given a year-by-year count of papers on a
topic. In 2-3 plain-English sentences, describe whether interest in
this topic appears to be rising, plateauing, or declining based on the
counts. If the data is too sparse or narrow a window to say anything
meaningful, say that plainly instead of overstating a trend.
"""


def run_trend_agent(
    papers: List[RetrievedPaper],
) -> Tuple[str, Optional[matplotlib.figure.Figure]]:
    year_counts = {}
    for p in papers:
        year_counts[p.year] = year_counts.get(p.year, 0) + 1

    if len(year_counts) < 2:
        return (
            "Insufficient year spread in the retrieved papers to assess a trend.",
            None,
        )

    fig = compute_year_trend(year_counts)

    counts_text = ", ".join(f"{year}: {count}" for year, count in sorted(year_counts.items()))
    summary = get_completion(prompt=counts_text, system=SYSTEM_PROMPT)

    return summary, fig