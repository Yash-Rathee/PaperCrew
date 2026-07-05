"""
Scout Agent — retrieval only.

Given a natural-language query, embeds it and pulls the top-k most
relevant papers from the FAISS index built during ingestion. This is
the "commodity" layer every peer project already does; kept
deliberately simple since the differentiation lives in the agents
downstream of this one.

Depends on (to be scaffolded next):
    src.indexing.faiss_index.load_index() -> (faiss.Index, list[dict])
    src.indexing.faiss_index.embed_query(query: str) -> np.ndarray
    src.utils.schemas.RetrievedPaper
    src.utils.config.DEFAULT_TOP_K
"""

from typing import List

from src.indexing.faiss_index import load_index, embed_query
from src.utils.schemas import RetrievedPaper
from src.utils.config import DEFAULT_TOP_K


def run_scout(query: str, top_k: int = DEFAULT_TOP_K) -> List[RetrievedPaper]:
    index, corpus_lookup = load_index()
    query_vector = embed_query(query)

    _, indices = index.search(query_vector, top_k)

    results: List[RetrievedPaper] = []
    for idx in indices[0]:
        if idx == -1:
            continue
        record = corpus_lookup[idx]
        results.append(
            RetrievedPaper(
                title=record["title"],
                abstract=record["abstract"],
                year=record["year"],
                authors=record.get("authors", []),
                url=record.get("url", ""),
            )
        )
    return results