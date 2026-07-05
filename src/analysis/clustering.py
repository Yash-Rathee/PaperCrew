"""
Clustering + sparse-region detection.

cluster_embeddings() is plain KMeans -- reused from the exploration
notebook once a sensible k has been picked via the elbow plot there.

find_sparse_regions() implements the "gap" heuristic: among all pairs
of clusters, find the two whose centroids are closest together (i.e.
topically adjacent) yet still distinct clusters -- adjacent-but-not-
merged suggests a boundary that's under-explored rather than two
unrelated fields. Returns the paper indices belonging to each of that
pair, which gap_finder_agent hands to the LLM for framing.
"""

from typing import List, Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist


def cluster_embeddings(embeddings: np.ndarray, n_clusters: int) -> np.ndarray:
    n_clusters = max(2, min(n_clusters, len(embeddings) - 1))
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    return km.fit_predict(embeddings)


def find_sparse_regions(
    embeddings: np.ndarray, labels: np.ndarray
) -> Tuple[Optional[List[int]], Optional[List[int]]]:
    unique_labels = sorted(set(labels))
    if len(unique_labels) < 2:
        return None, None

    centroids = {
        label: embeddings[labels == label].mean(axis=0) for label in unique_labels
    }

    best_pair = None
    best_distance = float("inf")

    for i, label_a in enumerate(unique_labels):
        for label_b in unique_labels[i + 1 :]:
            distance = cdist(
                [centroids[label_a]], [centroids[label_b]]
            )[0][0]
            if distance < best_distance:
                best_distance = distance
                best_pair = (label_a, label_b)

    if best_pair is None:
        return None, None

    label_a, label_b = best_pair
    idx_a = [i for i, l in enumerate(labels) if l == label_a]
    idx_b = [i for i, l in enumerate(labels) if l == label_b]

    return idx_a, idx_b