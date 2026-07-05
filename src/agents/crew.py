"""
CrewAI orchestration.

Wires the five agents into a single pipeline and assembles a
ResearchBrief for the Streamlit UI. Retrieval, clustering, and trend
math are deterministic Python (not worth spending agent "reasoning" on)
— CrewAI Agents/Tasks are used to scope and document the LLM-judgment
steps (contradiction detection, methodology critique, gap framing,
trend reading), while the actual execution and schema validation for
each step happens in the corresponding run_* function so outputs stay
independently unit-testable (see test_agents.py) regardless of
CrewAI's own execution loop.

Depends on (to be scaffolded next):
    src.utils.schemas.ResearchBrief
    src.utils.config.DEFAULT_TOP_K
"""

from crewai import Agent, Task, Crew, Process

from src.agents.scout_agent import run_scout
from src.agents.contradiction_agent import run_contradiction_agent
from src.agents.critic_agent import run_critic_agent
from src.agents.gap_finder_agent import run_gap_finder
from src.agents.trend_agent import run_trend_agent
from src.utils.schemas import ResearchBrief
from src.utils.config import DEFAULT_TOP_K


def _build_agents() -> dict:
    literature_scout = Agent(
        role="Literature Scout",
        goal="Retrieve the most relevant papers for a given research query",
        backstory=(
            "An expert research librarian who quickly finds the most "
            "relevant papers on any topic from the indexed corpus."
        ),
        verbose=False,
    )

    contradiction_analyst = Agent(
        role="Contradiction Analyst",
        goal="Identify genuine points of disagreement between papers",
        backstory=(
            "A skeptical peer reviewer who cross-checks claims across "
            "papers instead of taking any single one at face value."
        ),
        verbose=False,
    )

    methodology_critic = Agent(
        role="Methodology Critic",
        goal="Score papers against a fixed methodology rubric",
        backstory=(
            "A rigorous reviewer focused purely on methodological "
            "soundness, not novelty or writing quality."
        ),
        verbose=False,
    )

    gap_finder = Agent(
        role="Research Gap Finder",
        goal="Propose plausible, under-explored research directions",
        backstory=(
            "A research strategist who looks for white space between "
            "active sub-fields rather than restating existing work."
        ),
        verbose=False,
    )

    trend_forecaster = Agent(
        role="Trend Forecaster",
        goal="Read publication trends over time for a topic",
        backstory=(
            "An analyst who tracks how research attention shifts across "
            "years without overstating thin data."
        ),
        verbose=False,
    )

    return {
        "scout": literature_scout,
        "contradiction": contradiction_analyst,
        "critic": methodology_critic,
        "gap_finder": gap_finder,
        "trend": trend_forecaster,
    }


def run_papercrew(query: str, top_k: int = DEFAULT_TOP_K) -> ResearchBrief:
    agents = _build_agents()

    # --- Step 1: retrieval (deterministic, not an LLM judgment call) ---
    papers = run_scout(query, top_k=top_k)

    if not papers:
        return ResearchBrief(
            consensus_summary="No relevant papers found for this query in the corpus.",
            contradictions=[],
            methodology_reviews=[],
            research_gap="N/A — no papers retrieved.",
            gap_chart=None,
            trend_summary="N/A — no papers retrieved.",
            trend_chart=None,
            retrieved_papers=[],
        )

    # --- Step 2: CrewAI tasks scope/document the LLM-judgment agents ---
    contradiction_task = Task(
        description=f"Cross-check claims across the {len(papers)} retrieved papers for query: '{query}'",
        expected_output="A list of genuine contradictions with attributed stances",
        agent=agents["contradiction"],
    )

    critic_task = Task(
        description=f"Score each of the {len(papers)} retrieved papers against the methodology rubric",
        expected_output="A methodology score and justification per paper",
        agent=agents["critic"],
    )

    gap_task = Task(
        description="Identify a candidate under-explored research direction from the retrieved papers",
        expected_output="A 2-4 sentence hedged research gap statement",
        agent=agents["gap_finder"],
    )

    trend_task = Task(
        description="Assess the publication trend over time for the retrieved papers",
        expected_output="A short trend summary",
        agent=agents["trend"],
    )

    Crew(
        agents=list(agents.values()),
        tasks=[contradiction_task, critic_task, gap_task, trend_task],
        process=Process.sequential,
        verbose=False,
    )

    contradictions = run_contradiction_agent(papers)
    methodology_reviews = run_critic_agent(papers)
    research_gap, gap_chart = run_gap_finder(papers)
    trend_summary, trend_chart = run_trend_agent(papers)

    consensus_summary = _summarize_consensus(papers, contradictions)

    return ResearchBrief(
        consensus_summary=consensus_summary,
        contradictions=contradictions,
        methodology_reviews=methodology_reviews,
        research_gap=research_gap,
        gap_chart=gap_chart,
        trend_summary=trend_summary,
        trend_chart=trend_chart,
        retrieved_papers=papers,
    )


def _summarize_consensus(papers, contradictions) -> str:
    if not contradictions:
        return (
            f"Across the {len(papers)} retrieved papers, no significant "
            "contradictions were flagged — the literature broadly agrees "
            "on the core claims relevant to this query."
        )
    return (
        f"Across the {len(papers)} retrieved papers, {len(contradictions)} "
        "point(s) of disagreement were flagged (see below). Treat these as "
        "areas where the literature has not converged."
    )