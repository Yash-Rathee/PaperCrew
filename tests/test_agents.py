"""
Tests for PaperCrew agents.

These are structural/contract tests: they check that each agent returns
data in the expected schema shape, not that the LLM's judgment is
"correct" (that's inherently subjective and reviewed manually via the
demo query — see README).
"""

import pytest

from src.agents.scout_agent import run_scout
from src.agents.contradiction_agent import run_contradiction_agent
from src.agents.critic_agent import run_critic_agent
from src.agents.gap_finder_agent import run_gap_finder
from src.agents.trend_agent import run_trend_agent
from src.utils.schemas import (
    RetrievedPaper,
    ContradictionReport,
    MethodologyReview,
)

SAMPLE_QUERY = "efficiency tradeoffs in retrieval-augmented generation"


@pytest.fixture(scope="module")
def sample_papers():
    papers = run_scout(SAMPLE_QUERY, top_k=5)
    assert len(papers) > 0, "Scout agent returned no papers for a known-good query"
    return papers


def test_scout_returns_valid_papers(sample_papers):
    for p in sample_papers:
        assert isinstance(p, RetrievedPaper)
        assert p.title
        assert p.abstract
        assert p.year > 1990


def test_contradiction_agent_output_shape(sample_papers):
    result = run_contradiction_agent(sample_papers)
    assert isinstance(result, list)
    for item in result:
        assert isinstance(item, ContradictionReport)
        assert item.topic
        assert len(item.stances) >= 2, "A contradiction needs at least two opposing stances"


def test_critic_agent_scores_in_range(sample_papers):
    reviews = run_critic_agent(sample_papers)
    assert len(reviews) == len(sample_papers)
    for r in reviews:
        assert isinstance(r, MethodologyReview)
        assert 0 <= r.score <= 5
        assert r.justification


def test_gap_finder_returns_nonempty_statement(sample_papers):
    gap, chart = run_gap_finder(sample_papers)
    assert isinstance(gap, str)
    assert len(gap.strip()) > 0
    # chart may be None if no sparse region was found, but if present
    # it should be a real matplotlib figure, not a stray string/etc.
    if chart is not None:
        import matplotlib.figure
        assert isinstance(chart, matplotlib.figure.Figure)


def test_trend_agent_handles_small_corpus(sample_papers):
    # trend agent should not crash on a small sample; it should degrade
    # gracefully (e.g. "insufficient data" message) rather than error
    summary, chart = run_trend_agent(sample_papers)
    assert isinstance(summary, str)
    assert len(summary.strip()) > 0


def test_empty_paper_list_does_not_crash():
    assert run_contradiction_agent([]) == []
    assert run_critic_agent([]) == []
    gap, chart = run_gap_finder([])
    assert isinstance(gap, str)
    assert chart is None