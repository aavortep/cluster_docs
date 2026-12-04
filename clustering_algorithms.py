import random
import time

import numpy as np

from MedoidIndex import MedoidIndex
from index_io import build_tfidf_matrix
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix
from sklearn.cluster import MiniBatchKMeans
from index_io import load_index_statistics
from tools import jaccard_distance, _stream_cluster

EPS = 1e-12


def single_scan_clustering(store, radius, max_num_clusters,
                           progress_every=1_000_000):
    started = time.perf_counter()
    doc_order = store.order_by_decreasing_length()

    with store.open() as handle:
        clusters, medoids = _stream_cluster(
            store, handle, doc_order, radius, max_num_clusters,
            progress_every=progress_every, label="single_scan")

    return {
        "method": "single_scan", "kind": "medoid",
        "clusters": clusters, "medoids": medoids, "num_clusters": len(medoids),
        "params": {"radius": radius, "max_num_clusters": max_num_clusters},
        "elapsed_seconds": time.perf_counter() - started,
    }


def two_scan_clustering(store, radius1, radius2, max_num_clusters,
                        sub_max_num_clusters, progress_every=1_000_000):
    if radius1 <= radius2:
        raise ValueError("radius1 must be greater than radius2")

    started = time.perf_counter()
    doc_order = store.order_by_decreasing_length()

    with store.open() as handle:
        coarse_clusters, coarse_medoids = _stream_cluster(
            store, handle, doc_order, radius1, max_num_clusters,
            progress_every=progress_every, label="two_scan/coarse")

        clusters = {}
        for members in coarse_clusters.values():
            sub_order = store.order_by_decreasing_length(members)
            sub_clusters, _ = _stream_cluster(
                store, handle, sub_order, radius2, sub_max_num_clusters)
            clusters.update(sub_clusters)

    return {
        "method": "two_scan", "kind": "medoid",
        "clusters": clusters, "medoids": list(clusters), "num_clusters": len(clusters),
        "num_coarse_clusters": len(coarse_medoids),
        "params": {"radius1": radius1, "radius2": radius2,
                   "max_num_clusters": max_num_clusters,
                   "sub_max_num_clusters": sub_max_num_clusters},
        "elapsed_seconds": time.perf_counter() - started,
    }


def k_medoids_clustering(store, k, sample_size, max_iterations=15,
                         random_state=42, progress_every=1_000_000):
    rng = random.Random(random_state)
    population = list(range(1, store.n + 1))
    sample = rng.sample(population, min(sample_size, len(population)))

    started = time.perf_counter()

    with store.open() as handle:
        sample_sets = {doc_id: store.term_ids(handle, doc_id) for doc_id in sample}

        cache = {}

        def distance(a, b):
            if a == b:
                return 0.0
            key = (a, b) if a < b else (b, a)
            if key not in cache:
                cache[key] = jaccard_distance(sample_sets[a], sample_sets[b])
            return cache[key]

        medoids = rng.sample(sample, k)
        for _ in range(max_iterations):
            assignment = {medoid: [] for medoid in medoids}
            for doc_id in sample:
                assignment[min(medoids, key=lambda m: distance(doc_id, m))].append(doc_id)

            updated, changed = [], False
            for medoid, members in assignment.items():
                if not members:
                    updated.append(medoid)
                    continue
                best = min(members, key=lambda c: sum(distance(c, o) for o in members))
                updated.append(best)
                changed = changed or best != medoid
            medoids = updated
            if not changed:
                break
        index = MedoidIndex()
        for medoid in medoids:
            index.add(sample_sets[medoid])

        clusters = {medoid: [] for medoid in medoids}
        for i, doc_id in enumerate(population):
            doc_set = store.term_ids(handle, doc_id)
            position, _ = index.nearest(doc_set)
            clusters[medoids[position]].append(doc_id)
            if progress_every and (i + 1) % progress_every == 0:
                print(f"  [k_medoids] assigned {i + 1}/{len(population)}", flush=True)

    return {
        "method": "k_medoids", "kind": "medoid",
        "clusters": clusters, "medoids": medoids, "num_clusters": len(medoids),
        "params": {"k": k, "sample_size": len(sample)},
        "elapsed_seconds": time.perf_counter() - started,
    }


def compute_cluster_centroids(matrix, labels, k):
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=k).astype(np.float64)
    weights = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)

    assignment = csr_matrix((weights[labels], (labels, np.arange(matrix.shape[0]))),
                            shape=(k, matrix.shape[0]))
    return normalize(assignment @ matrix, norm="l2", axis=1)


def k_means_clustering(_, index_dir, k,
                       random_state, fit_sample_size=None, max_iter=100, batch_size=100_000,
                       n_init=1, max_no_improvement=100, stats=None):
    started = time.perf_counter()
    if stats is None:
        stats = load_index_statistics(index_dir)
    matrix = build_tfidf_matrix(
        index_dir / "lexicon.jsonl", index_dir / "postings.bin",
        stats["documents"], stats["vocabulary_size"], stats["total_postings"])

    model = MiniBatchKMeans(n_clusters=k, random_state=random_state, max_iter=max_iter,
                            batch_size=batch_size, n_init=n_init,
                            max_no_improvement=max_no_improvement)
    if fit_sample_size is None:
        fit_sample_size = max(50_000, 250 * k)

    n_rows = matrix.shape[0]
    if fit_sample_size and fit_sample_size < n_rows:
        rng = np.random.default_rng(random_state)
        fit_rows = np.sort(rng.choice(n_rows, size=fit_sample_size, replace=False))
        print(f"  [k_means] fiting k={k} on a {fit_sample_size}-document sample "
              f"of {n_rows}", flush=True)
        model.fit(matrix[fit_rows])
    else:
        print(f"  [k_means] fiting k={k} on all {n_rows} documents", flush=True)
        model.fit(matrix)

    print(f"  [k_means] fit done (n_iter={model.n_iter_}); asigning the collection",
          flush=True)
    labels = model.predict(matrix)

    clusters = {label: [] for label in range(k)}
    for doc_id, label in enumerate(labels, start=1):
        clusters[int(label)].append(doc_id)

    return {
        "method": "k_means", "kind": "centroid",
        "clusters": clusters, "labels": labels, "matrix": matrix,
        "num_clusters": k, "params": {"k": k},
        "elapsed_seconds": time.perf_counter() - started,
    }


def prune_rows_to_top_terms(matrix, max_terms_per_row):
    matrix = matrix.tocsr()
    indptr, indices, data = matrix.indptr, matrix.indices, matrix.data

    keep = []
    for row in range(matrix.shape[0]):
        start, end = indptr[row], indptr[row + 1]
        if end - start <= max_terms_per_row:
            keep.append(np.arange(start, end))
        else:
            top = np.argpartition(data[start:end], -max_terms_per_row)[-max_terms_per_row:]
            keep.append(start + top)

    keep = np.concatenate(keep) if keep else np.array([])
    keep.sort()
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(indptr))[keep]
    return csr_matrix((data[keep], (rows, indices[keep])), shape=matrix.shape)


def cluster_distance_matrix(result, store, max_terms_per_centroid=2000):
    if result["kind"] == "medoid":
        cluster_ids = list(result["clusters"])
        with store.open() as handle:
            sets = [store.term_ids(handle, medoid) for medoid in cluster_ids]
        n = len(cluster_ids)
        dist = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                dist[i, j] = dist[j, i] = jaccard_distance(sets[i], sets[j])
        return cluster_ids, dist

    k = result["num_clusters"]
    centroids = compute_cluster_centroids(result["matrix"], result["labels"], k)
    if max_terms_per_centroid:
        centroids = normalize(prune_rows_to_top_terms(centroids, max_terms_per_centroid),
                              norm="l2", axis=1)
    dist = 1.0 - (centroids @ centroids.T).toarray()
    np.fill_diagonal(dist, 0.0)
    return list(range(k)), dist


def _nearest_neighbour_tour(dist):
    n = dist.shape[0]
    visited = np.zeros(n, dtype=bool)
    visited[0] = True
    tour, current = [0], 0
    for _ in range(n - 1):
        row = dist[current].copy()
        row[visited] = np.inf
        current = int(np.argmin(row))
        tour.append(current)
        visited[current] = True
    return tour


def _two_opt(tour, dist, max_passes=5):
    tour = np.asarray(tour)
    n = len(tour)
    for _ in range(max_passes):
        improved = False
        for i in range(1, n - 2):
            a, b = tour[i - 1], tour[i]
            c, d = tour[i + 1:n - 1], tour[i + 2:n]
            if len(c) == 0:
                break
            delta = (dist[a, c] + dist[b, d]) - (dist[a, b] + dist[c, d])
            best = int(np.argmin(delta))
            if delta[best] < -EPS:
                j = i + 1 + best
                tour[i:j + 1] = tour[i:j + 1][::-1]
                improved = True
        if not improved:
            break
    return tour.tolist()


def tsp_cluster_order(cluster_ids, dist, use_two_opt=True, max_passes=5):
    started = time.perf_counter()
    if len(cluster_ids) <= 2:
        order = list(range(len(cluster_ids)))
    else:
        order = _nearest_neighbour_tour(dist)
        if use_two_opt:
            order = _two_opt(order, dist, max_passes=max_passes)
    return {
        "ordered_cluster_ids": [cluster_ids[i] for i in order],
        "elapsed_seconds": time.perf_counter() - started,
    }


def assign_new_doc_ids(clusters, ordered_cluster_ids, num_documents):
    old_to_new = np.zeros(num_documents)
    next_id = 1
    for cluster_id in ordered_cluster_ids:
        members = np.sort(np.asarray(clusters[cluster_id]))
        old_to_new[members - 1] = np.arange(next_id, next_id + len(members))
        next_id += len(members)

    assigned = next_id - 1
    if assigned != np.count_nonzero(old_to_new):
        raise ValueError("docuement was asigned two times")
    return old_to_new


def reorder_documents(result, store, num_documents=None, use_two_opt=True,
                      max_passes=5):
    started = time.perf_counter()
    cluster_ids, dist = cluster_distance_matrix(result, store)
    matrix_seconds = time.perf_counter() - started

    tsp = tsp_cluster_order(cluster_ids, dist, use_two_opt=use_two_opt, max_passes=max_passes)
    tsp["tour_seconds"] = tsp["elapsed_seconds"]
    tsp["distance_matrix_seconds"] = matrix_seconds
    tsp["elapsed_seconds"] = time.perf_counter() - started

    old_to_new = assign_new_doc_ids(
        result["clusters"], tsp["ordered_cluster_ids"],
        num_documents or store.n)
    return {"old_to_new": old_to_new, "tsp": tsp, "distance_matrix": dist}
