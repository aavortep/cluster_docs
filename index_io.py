import json
import pickle
import time

from pathlib import Path

import math
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
import numpy as np


def load_index_statistics(index_dir):
    return json.loads((Path(index_dir) / "index_statistics.json").read_text())


class DocumentStore:

    def __init__(self, documents_path):
        self.documents_path = Path(documents_path)
        self.offsets = None  # int64, indexed by doc_id - 1
        self.lengths = None  # int32, indexed by doc_id - 1

    @property
    def n(self):
        return len(self.offsets)

    def build_index(self, progress_every=2_000_000):
        started = time.perf_counter()
        offsets, lengths = [], []
        with self.documents_path.open("rb") as f:
            offset = f.tell()
            line = f.readline()
            while line:
                record = json.loads(line)
                offsets.append(offset)
                lengths.append(len(record["term_ids"]))
                offset = f.tell()
                if progress_every and len(offsets) % progress_every == 0:
                    print(f"  indexed {len(offsets):,} documents", flush=True)
                line = f.readline()

        self.offsets = np.array(offsets)
        self.lengths = np.array(lengths)
        print(f"DocumentStore: {self.n:,} document in "
              f"{time.perf_counter() - started:.1f}s", flush=True)
        return self

    def save_index(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"offsets": self.offsets, "lengths": self.lengths}, f,
                        )
        return Path(path)

    def load_index(self, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.offsets, self.lengths = data["offsets"], data["lengths"]
        return self

    @classmethod
    def open_cached(cls, documents_path, cache_path):
        store = cls(documents_path)
        if Path(cache_path).exists():
            return store.load_index(cache_path)
        store.build_index()
        store.save_index(cache_path)
        return store

    def open(self):
        return self.documents_path.open("r", encoding="utf-8")

    def term_ids(self, handle, doc_id):
        handle.seek(int(self.offsets[doc_id - 1]))
        return set(json.loads(handle.readline())["term_ids"])

    def order_by_decreasing_length(self, doc_ids=None):
        if doc_ids is None:
            return (np.argsort(-self.lengths, kind="stable") + 1).tolist()
        doc_ids = np.asarray(doc_ids)
        order = np.argsort(-self.lengths[doc_ids - 1], kind="stable")
        return doc_ids[order].tolist()


def iter_lexicon(lexicon_path):
    with open(lexicon_path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def read_postings(handle, offset, df):
    handle.seek(offset)
    raw = handle.read(df * 8)
    return np.frombuffer(raw, dtype=">u4").reshape(-1, 2).astype(np.int64)


def build_tfidf_matrix(lexicon_path, postings_path, n_docs, n_terms, total_postings,
                       progress_every=1_000_000):
    started = time.perf_counter()

    rows = np.empty(total_postings, dtype=np.int32)
    cols = np.empty(total_postings, dtype=np.int32)
    data = np.empty(total_postings, dtype=np.float32)

    cursor = 0
    with open(postings_path, "rb") as postings:
        for i, entry in enumerate(iter_lexicon(lexicon_path)):
            df = entry["df"]
            idf = math.log((n_docs + 1) / (df + 1)) + 1.0
            pairs = read_postings(postings, entry["offset"], df)

            count = len(pairs)
            rows[cursor:cursor + count] = pairs[:, 0] - 1
            cols[cursor:cursor + count] = entry["term_id"] - 1
            data[cursor:cursor + count] = pairs[:, 1].astype(np.float32) * idf
            cursor += count

            if progress_every and (i + 1) % progress_every == 0:
                print(f"  [tfidf] {i + 1:,} terms, {cursor:,} postings", flush=True)

    matrix = csr_matrix((data[:cursor], (rows[:cursor], cols[:cursor])),
                        shape=(n_docs, n_terms))
    matrix = normalize(matrix, norm="l2", axis=1)
    print(f"TF-IDF matrix {matrix.shape}, nnz={matrix.nnz:,} "
          f"in {time.perf_counter() - started:.1f}s", flush=True)
    return matrix


def save_new_to_old_bin(old_to_new, path, byteorder=">"):
    old_to_new = np.asarray(old_to_new)
    new_to_old = (np.argsort(old_to_new, kind="stable") + 1).astype(f"{byteorder}u4")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_to_old.tofile(path)
    return path
