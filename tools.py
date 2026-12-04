from MedoidIndex import MedoidIndex


def jaccard_similarity(set_a, set_b):
    if not set_a and not set_b:
        return 1.0
    union = len(set_a | set_b)
    return len(set_a & set_b) / union if union else 0.0


def jaccard_distance(set_a, set_b):
    return 1.0 - jaccard_similarity(set_a, set_b)


def _stream_cluster(store, handle, doc_order, radius, max_num_clusters,
                    progress_every=0, label=""):
    index = MedoidIndex()
    medoids = []
    clusters = {}

    for i, doc_id in enumerate(doc_order):
        doc_set = store.term_ids(handle, doc_id)
        position, best_distance = index.nearest(doc_set)

        at_cap = max_num_clusters is not None and len(medoids) >= max_num_clusters
        if position is not None and (best_distance < radius or at_cap):
            clusters[medoids[position]].append(doc_id)
        else:
            index.add(doc_set)
            medoids.append(doc_id)
            clusters[doc_id] = [doc_id]

        if progress_every and (i + 1) % progress_every == 0:
            print(f"  [{label}] {i + 1}/{len(doc_order)} documents, "
                  f"{len(medoids)} clusters", flush=True)

    return clusters, medoids
