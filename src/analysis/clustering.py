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

plot_gap_regions() renders the PCA-projected clusters so the gap
statement isn't just LLM text -- it's visibly grounded in the actual
embedding geometry a reviewer can inspect.
"""

from typing import List, Optional, Tuple

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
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


def plot_gap_regions(
    embeddings: np.ndarray,
    labels: np.ndarray,
    idx_a: List[int],
    idx_b: List[int],
) -> matplotlib.figure.Figure:
    """
    2D PCA projection of all retrieved papers, colored by cluster, with
    the two clusters that produced the gap statement outlined so a
    reviewer can see *why* that pair was flagged as adjacent-but-sparse
    rather than taking the LLM's framing on faith.
    """
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embeddings)

    highlighted = set(idx_a) | set(idx_b)
    other_mask = np.array([i not in highlighted for i in range(len(labels))])

    fig, ax = plt.subplots(figsize=(6, 5))

    if other_mask.any():
        ax.scatter(
            coords[other_mask, 0],
            coords[other_mask, 1],
            c=labels[other_mask],
            cmap="tab10",
            alpha=0.35,
            s=40,
            label="other clusters",
        )

    ax.scatter(
        coords[idx_a, 0],
        coords[idx_a, 1],
        color="crimson",
        edgecolors="black",
        s=70,
        label="cluster A (gap boundary)",
    )
    ax.scatter(
        coords[idx_b, 0],
        coords[idx_b, 1],
        color="royalblue",
        edgecolors="black",
        s=70,
        label="cluster B (gap boundary)",
    )

    ax.set_title("Cluster geometry behind the identified gap")
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    return fig