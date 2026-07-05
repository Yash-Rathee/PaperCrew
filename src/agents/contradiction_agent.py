"""
Contradiction / Consensus Agent.

Takes a set of retrieved papers and asks the LLM to extract claims per
paper on shared sub-topics, then flags where two or more papers make
conflicting claims (different reported results, contradictory
conclusions, incompatible assumptions).

This is the highest-risk agent in the system — LLM judgment on "is
this actually a contradiction" is subjective (see roadmap weak
points). Outputs are constrained to structured JSON so downstream code
and tests don't have to parse free text, and every claim keeps its
source paper attached so a human can verify it.

Depends on:
    src.llm.clients.get_completion(prompt: str, system: str) -> str
    src.utils.schemas.RetrievedPaper, ContradictionReport, Stance
"""

import json
from typing import List

from src.llm.clients import get_completion
from src.utils.schemas import RetrievedPaper, ContradictionReport, Stance

SYSTEM_PROMPT = """You are a research literature analyst. You will be given
a list of paper abstracts. Identify specific points where two or more
papers make conflicting or inconsistent claims about the same narrow
topic (e.g. different reported metrics on the same benchmark, opposing
conclusions about the same technique, incompatible assumptions).

Do NOT invent contradictions. If papers largely agree or don't overlap
enough to compare, return an empty list.

Respond ONLY with valid JSON in this exact shape, nothing else:
[
  {
    "topic": "short description of the specific point of disagreement",
    "stances": [
      {"paper_title": "...", "claim": "..."},
      {"paper_title": "...", "claim": "..."}
    ]
  }
]
"""


def _build_user_prompt(papers: List[RetrievedPaper]) -> str:
    blocks = [
        f"Title: {p.title}\nYear: {p.year}\nAbstract: {p.abstract}" for p in papers
    ]
    return "\n\n---\n\n".join(blocks)


def run_contradiction_agent(papers: List[RetrievedPaper]) -> List[ContradictionReport]:
    if len(papers) < 2:
        return []

    raw_response = get_completion(prompt=_build_user_prompt(papers), system=SYSTEM_PROMPT)

    try:
        parsed = json.loads(raw_response)
    except json.JSONDecodeError:
        # LLM didn't return clean JSON -- fail safe rather than crash the crew
        return []

    reports: List[ContradictionReport] = []
    for item in parsed:
        stances = [Stance(**s) for s in item.get("stances", [])]
        if len(stances) < 2:
            continue
        reports.append(ContradictionReport(topic=item["topic"], stances=stances))

    return reports