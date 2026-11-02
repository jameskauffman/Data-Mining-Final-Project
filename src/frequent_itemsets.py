
"""Frequent itemset"""

from collections import defaultdict

import numpy as np
import scipy.sparse as sp

from .metrics import PAD


class FrequentItemsetsRecommender:
    """Recommend songs using frequent pairs and association rules."""

    name = "frequent_itemsets"

    def __init__(self, min_support=20, min_confidence=0.05,
                 max_tracks=2000):
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.max_tracks = max_tracks
        self.rules = {}

    def fit(self, X_train):
        """Learn frequent song pairs from training playlists."""
        X = X_train.tocsr().astype(np.int64)
        X.sum_duplicates()
        X.data[:] = 1

        n_playlists, n_tracks = X.shape

        counts = np.asarray(X.sum(axis=0)).ravel()

        # Keep tracks meeting the minimum support.
        frequent = np.flatnonzero(counts >= self.min_support)

        # Limit the number of tracks to control memory.
        order = np.lexsort((frequent, -counts[frequent]))
        frequent = frequent[order[:self.max_tracks]]

        self.rules = {}
        self.n_frequent_pairs = 0

        if len(frequent) < 2:
            return self

        # Count songs that appear together.
        X_small = X[:, frequent]
        cooccurrence = (X_small.T @ X_small).tocsr()
        cooccurrence.setdiag(0)
        cooccurrence.eliminate_zeros()

        for i in range(len(frequent)):
            start = cooccurrence.indptr[i]
            end = cooccurrence.indptr[i + 1]

            targets = []
            for pos in range(start, end):
                j = cooccurrence.indices[pos]
                pair_count = int(cooccurrence.data[pos])

                if pair_count < self.min_support:
                    continue

                confidence = pair_count / counts[frequent[i]]

                if confidence < self.min_confidence:
                    continue

                support_b = counts[frequent[j]] / n_playlists
                lift = confidence / support_b

                score = confidence * lift
                targets.append((int(frequent[j]), float(score)))

            if targets:
                self.rules[int(frequent[i])] = targets
                self.n_frequent_pairs += len(targets)

        return self

    def recommend(self, query_rows, k=500):
        """Rank missing songs using learned association rules."""
        queries = query_rows.tocsr()

        recs = np.full(
            (queries.shape[0], k),
            PAD,
            dtype=np.int64
        )

        for i in range(queries.shape[0]):
            start = queries.indptr[i]
            end = queries.indptr[i + 1]
            visible = set(queries.indices[start:end])

            scores = defaultdict(float)

            for song in visible:
                for candidate, score in self.rules.get(song, []):
                    if candidate not in visible:
                        scores[candidate] += score

            ranked = sorted(
                scores,
                key=lambda track: (-scores[track], track)
            )

            top = ranked[:k]
            recs[i, :len(top)] = top

        return recs
