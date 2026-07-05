"""
Embedding generation.

Thin wrapper around Sentence-Transformers so the model loads once
(module-level cache) instead of once per call -- matters once the
gap_finder and faiss_index modules both need embeddings in the same
run.
"""

from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from src.utils.config import EMBEDDING_MODEL_NAME


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def embed_texts(texts: List[str]) -> np.ndarray:
    model = _get_model()
    return model.encode(texts, show_progress_bar=False, convert_to_numpy=True)


def embed_single(text: str) -> np.ndarray:
    return embed_texts([text])[0]