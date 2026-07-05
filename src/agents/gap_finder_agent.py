"""
Research Gap Finder Agent.

Runs clustering over the retrieved papers' embeddings, identifies the
sparsest regions between dense clusters, and asks the LLM to turn that
geometric signal into a plain-English candidate research direction.

Important framing (see roadmap weak points): a sparse region between
clusters is a CANDIDATE gap, not a confirmed discovery — it may just
mean the intersection genuinely isn't useful. The prompt below keeps
the LLM's output appropriately hedged.

Also returns the underlying PCA/cluster chart alongside the gap
statement, so the UI can show the evidence behind the claim rather
than presenting it as unsupported LLM text (see gap_chart in
ResearchBrief / streamlit_app.py).

Depends on:
    src.analysis.clustering.cluster_embeddings(embeddings, n_clusters) -> labels
    src.analysis.clustering.find_sparse_regions(embeddings, labels) -> (idx_a, idx_b)
    src.analysis.clustering.plot_gap_regions(embeddings, labels, idx_a, idx_b) -> Figure
    src.indexing.embedder.embed_texts(texts: list[str]) -> np.ndarray
    src.llm.clients.get_completion(prompt: str, system: str) -> str
    src.utils.schemas.RetrievedPaper
    src.utils.config.GAP_FINDER_N_CLUSTERS
"""

from typing import List, Optional, Tuple

import matplotlib.figure

from src.analysis.clustering import (
    cluster_embeddings,
    find_sparse_regions,
    plot_gap_regions,
)
from src.indexing.embedder import embed_texts
from src.llm.clients import get_completion
from src.utils.schemas import RetrievedPaper
from src.utils.config import GAP_FINDER_N_CLUSTERS

SYSTEM_PROMPT = """You are a research strategist. You will be given two
groups of paper abstracts that sit in adjacent but distinct topic
clusters, with little work bridging them. Propose ONE specific,
plausible research question or direction that would combine ideas from
both groups.

Be appropriately hedged: frame this as a candidate direction worth
investigating, not a confirmed gap. If the two groups don't have any
plausible meaningful intersection, say so honestly instead of forcing
an answer.

Respond with 2-4 sentences of plain text only, no JSON, no headers.
"""


def run_gap_finder(
    papers: List[RetrievedPaper],
) -> Tuple[str, Optional[matplotlib.figure.Figure]]:
    if len(papers) < 4:
        return (
            "Not enough papers retrieved to identify a meaningful gap between clusters.",
            None,
        )

    embeddings = embed_texts([p.abstract for p in papers])
    n_clusters = min(GAP_FINDER_N_CLUSTERS, max(2, len(papers) // 2))
    labels = cluster_embeddings(embeddings, n_clusters=n_clusters)
    cluster_a_idx, cluster_b_idx = find_sparse_regions(embeddings, labels)

    if cluster_a_idx is None or cluster_b_idx is None:
        return "No clear sparse region found between clusters in this result set.", None

    group_a = "\n".join(f"- {papers[i].title}: {papers[i].abstract[:200]}" for i in cluster_a_idx)
    group_b = "\n".join(f"- {papers[i].title}: {papers[i].abstract[:200]}" for i in cluster_b_idx)

    prompt = f"Group A:\n{group_a}\n\nGroup B:\n{group_b}"

    gap_statement = get_completion(prompt=prompt, system=SYSTEM_PROMPT)
    gap_chart = plot_gap_regions(embeddings, labels, cluster_a_idx, cluster_b_idx)

    return gap_statement, gap_chart