import numpy as np
from array import array


class MedoidIndex:

    def __init__(self):
        self.postings = {}  # term_id -> array('i')
        self.sizes = np.zeros(64)
        self.count = 0

    def add(self, term_ids):
        position = self.count
        if position >= len(self.sizes):
            self.sizes = np.concatenate([self.sizes, np.zeros(len(self.sizes))])
        self.sizes[position] = len(term_ids)
        for term_id in term_ids:
            self.postings.setdefault(term_id, array("i")).append(position)
        self.count += 1
        return position

    def nearest(self, term_ids):
        n = self.count
        if not n:
            return None, float("inf")

        views = [np.frombuffer(self.postings[t], dtype=np.int32)
                 for t in term_ids if t in self.postings]
        if views:
            counts = np.bincount(np.concatenate(views), minlength=n)[:n]
        else:
            counts = np.zeros(n)

        distances = 1.0 - counts / (len(term_ids) + self.sizes[:n] - counts)
        position = int(np.argmin(distances))
        return position, float(distances[position])
