"""
Shared data contracts for PaperCrew.

Every agent returns (or is validated against) one of these models so
the pipeline, the Streamlit UI, and test_agents.py all agree on shape
without parsing free text at each boundary.
"""

from typing import Any, List, Optional

from pydantic import BaseModel, Field

try:
    import matplotlib.figure
    _FigureType = matplotlib.figure.Figure
except ImportError:  # pragma: no cover
    _FigureType = object


class RetrievedPaper(BaseModel):
    title: str
    abstract: str
    year: int
    authors: List[str] = Field(default_factory=list)
    url: str = ""


class Stance(BaseModel):
    paper_title: str
    claim: str


class ContradictionReport(BaseModel):
    topic: str
    stances: List[Stance]


class MethodologyReview(BaseModel):
    paper_title: str
    score: int = Field(ge=0, le=5)
    justification: str


class ResearchBrief(BaseModel):
    consensus_summary: str
    contradictions: List[ContradictionReport]
    methodology_reviews: List[MethodologyReview]
    research_gap: str
    gap_chart: Optional[Any] = None
    trend_summary: str
    trend_chart: Optional[Any] = None
    retrieved_papers: List[RetrievedPaper]

    class Config:
        arbitrary_types_allowed = True