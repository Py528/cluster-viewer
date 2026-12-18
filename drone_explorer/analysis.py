"""Task 7: similarity to a cluster anchor, bridge objects, path between objects.

Plain functions, exact code from the spec.
"""
import numpy as np
from scipy.sparse.csgraph import dijkstra
from sklearn.neighbors import NearestNeighbors, kneighbors_graph


def similarity_to(emb, anchor_ids):
    """Cosine similarity of every object to the mean of `anchor_ids`.

    Higher = closer to the anchor centroid. One value per row of `emb`.
    """
    c = emb[anchor_ids].mean(axis=0)
    c = c / np.linalg.norm(c)
    return emb @ c          # one value per object, higher = closer


def bridge_ids(emb, clusters, k=10):
    """Ids of objects whose k nearest neighbours span 2+ distinct clusters.

    These are the "bridge" objects sitting between clusters in embedding
    space; -1 (noise) neighbours are ignored.
    """
    k = min(k + 1, len(emb))
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(emb)
    _, idx = nn.kneighbors(emb)
    result = []
    for i, row in enumerate(idx):
        seen = {int(clusters[j]) for j in row if clusters[j] != -1}
        if len(seen) >= 2:
            result.append(i)
    return result


def path_between(emb, start, end, k=10):
    """Shortest path (list of ids, start..end) over the k-NN cosine graph.

    Returns [] when `end` is unreachable from `start`.
    """
    g = kneighbors_graph(emb, min(k, len(emb) - 1), mode="distance", metric="cosine")
    _, prev = dijkstra(g, directed=False, indices=start, return_predecessors=True)
    if start != end and prev[end] < 0:
        return []
    path = [end]
    while path[-1] != start:
        path.append(int(prev[path[-1]]))
    return path[::-1]