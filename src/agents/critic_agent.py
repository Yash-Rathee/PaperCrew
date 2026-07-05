"""
Methodology Critic Agent.

Scores each retrieved paper against a fixed, lightweight rubric:
1. Sample size / dataset scale mentioned
2. Comparison against baseline methods
3. Ablation studies or sensitivity analysis
4. Statistical significance / confidence reporting
5. Reproducibility signals (code/data release, clear setup)

This turns the system from "search engine" into something closer to a
reviewer's first pass. It's a rubric-constrained LLM call rather than
open-ended critique, specifically to keep scoring consistent across
papers and defensible when demoed.

Depends on:
    src.llm.clients.get_completion(prompt: str, system: str) -> str
    src.utils.schemas.RetrievedPaper, MethodologyReview
"""

import json
from typing import List

from src.llm.clients import get_completion
from src.utils.schemas import RetrievedPaper, MethodologyReview

SYSTEM_PROMPT = """You are reviewing research paper abstracts against a
fixed methodology rubric. For EACH paper, score it 0-5 based on how many
of the following the abstract indicates (1 point each, max 5):
1. Sample size / dataset scale is mentioned
2. Comparison against baseline methods
3. Ablation studies or sensitivity analysis
4. Statistical significance / confidence reporting
5. Reproducibility signals (code/data release, clear setup)

Note: abstracts often omit these details even when present in the full
paper -- score based only on what's stated, and say so in the
justification if the abstract is simply too short to judge fully.

Respond ONLY with valid JSON in this exact shape, nothing else:
[
  {"paper_title": "...", "score": 0-5, "justification": "one or two sentences"}
]
"""


def _build_user_prompt(papers: List[RetrievedPaper]) -> str:
    blocks = [f"Title: {p.title}\nAbstract: {p.abstract}" for p in papers]
    return "\n\n---\n\n".join(blocks)


def run_critic_agent(papers: List[RetrievedPaper]) -> List[MethodologyReview]:
    if not papers:
        return []

    raw_response = get_completion(prompt=_build_user_prompt(papers), system=SYSTEM_PROMPT)

    try:
        parsed = json.loads(raw_response)
    except json.JSONDecodeError:
        # fail safe: return neutral reviews rather than crash the crew
        return [
            MethodologyReview(
                paper_title=p.title,
                score=0,
                justification="Could not parse critic output for this run.",
            )
            for p in papers
        ]

    reviews: List[MethodologyReview] = []
    for item in parsed:
        reviews.append(
            MethodologyReview(
                paper_title=item["paper_title"],
                score=max(0, min(5, int(item["score"]))),
                justification=item["justification"],
            )
        )
    return reviews