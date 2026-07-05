"""
FAISS index build, persistence, and query.

Called two ways:
  - Offline (once, after ingestion): build_and_save_index() reads the
    raw corpus, embeds it, and writes both the FAISS index and a JSON
    lookup table to data/processed/.
  - Online (per query, from scout_agent): load_index() + embed_query()
    for retrieval.
"""

import json
from typing import List, Tuple

import faiss
import numpy as np

from src.indexing.embedder import embed_texts, embed_single
from src.utils.config import CORPUS_JSON_PATH, EMBEDDINGS_PATH, FAISS_INDEX_PATH


def build_and_save_index() -> None:
    with open(CORPUS_JSON_PATH, "r") as f:
        corpus: List[dict] = json.load(f)

    abstracts = [record["abstract"] for record in corpus]
    embeddings = embed_texts(abstracts).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    faiss.write_index(index, str(FAISS_INDEX_PATH))
    np.save(EMBEDDINGS_PATH, embeddings)

    print(f"Indexed {len(corpus)} papers -> {FAISS_INDEX_PATH}")


def load_index() -> Tuple[faiss.Index, List[dict]]:
    index = faiss.read_index(str(FAISS_INDEX_PATH))

    with open(CORPUS_JSON_PATH, "r") as f:
        corpus_lookup: List[dict] = json.load(f)

    if index.ntotal != len(corpus_lookup):
        raise ValueError(
            f"Index size ({index.ntotal}) doesn't match corpus size "
            f"({len(corpus_lookup)}) -- rebuild the index after any "
            "corpus change via build_and_save_index()."
        )

    return index, corpus_lookup


def embed_query(query: str) -> np.ndarray:
    vector = embed_single(query).astype("float32")
    return np.expand_dims(vector, axis=0)


if __name__ == "__main__":
    build_and_save_index()