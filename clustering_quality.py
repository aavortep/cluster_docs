import time

import numpy as np

from clustering_algorithms import MedoidIndex, compute_cluster_centroids


def calc_dist(index, term_ids):
    # jaccard to all medioids
    n = index.count
    views = []
    for t in term_ids:
        if t in index.postings:
            views.append(np.frombuffer(index.postings[t], dtype=np.int32))
    if views:
        counts = np.bincount(np.concatenate(views), minlength=n)[:n]
    else:
        counts = np.zeros(n)

    return 1.0 - counts / (len(term_ids) + index.sizes[:n] - counts)


def med_dist(store, medoid_ids, doc_ids, own):
    # return distance to own cluster and to closest cluster
    own_dist = np.empty(len(doc_ids))
    closest_dist = np.empty(len(doc_ids))
    with store.open() as h:
        index = MedoidIndex()

        for medoid in medoid_ids:
            index.add(store.term_ids(h, int(medoid)))

        for i, doc_id in enumerate(doc_ids):
            distances = calc_dist(index, store.term_ids(h, int(doc_id)))
            own_dist[i] = distances[own[i]]
            distances[own[i]] = float("inf")  # exclude own
            closest_dist[i] = distances.min()
    return own_dist, closest_dist


def centr_dist(matrix, labels, k, rows, chunk=2000):
    # return distance to own cluster and to closest cluster
    centroids = compute_cluster_centroids(matrix, labels, k)
    a = np.empty(len(rows))
    b = np.empty(len(rows))

    for start in range(0, len(rows), chunk):
        end = start + chunk
        block = rows[start:end]
        distances = 1.0 - (matrix[block] @ centroids.T).toarray()
        at = np.arange(len(block))
        own = labels[block]
        a[start:end] = distances[at, own]
        distances[at, own] = np.inf
        b[start:end] = distances.min(axis=1)
    return a, b


def evaluate(result, store, sample_size=20_000, random_state=42):
    # all metrics
    started = time.perf_counter()
    rng = np.random.default_rng(random_state)
    size = min(sample_size, store.n)
    picks = rng.choice(store.n, size=size, replace=False) + 1
    if result["kind"] == "medoid":
        medoids = list(result["clusters"])
        position = np.full(store.n, -1)
        for i, medoid in enumerate(medoids):
            position[np.asarray(result["clusters"][medoid]) - 1] = i
        docs = picks[~np.isin(picks, medoids)]
        own, closest = med_dist(store, medoids, docs, position[docs - 1])

    else:
        labels = np.asarray(result["labels"])
        own, closest = centr_dist(result["matrix"], labels, result["num_clusters"], picks - 1)

    denom = np.maximum(own, closest)
    s = np.divide(
        closest - own,
        denom,
        out=np.zeros_like(denom),
        where=denom > 0
    )
    non_empty = []
    ttl = 0
    for m in result["clusters"].values():
        ttl += len(m)
        if len(m) > 0:
            non_empty.append(len(m))

    return {
        "silhouette": float(s.mean()),
        "silhouette_se": float(s.std(ddof=1) / np.sqrt(len(s))),
        "intra_cluster_distance": float(own.mean()),
        "num_scored": int(len(s)),
        "num_clusters": result["num_clusters"],
        "num_non_empty_clusters": int(len(non_empty)),
        "cluster_size_min": int(min(non_empty)),
        "cluster_size_median": float(np.median(non_empty)),
        "cluster_size_max": int(max(non_empty)),
        "largest_cluster_pct": round(100 * int(max(non_empty)) / ttl, 2),
        "quality_seconds": time.perf_counter() - started,
    }
