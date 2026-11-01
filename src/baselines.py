"""Baseline recommenders for plan.md task T5."""

from __future__ import annotations

import numpy as np

from .metrics import PAD
from .split import SEED


class PopularityRecommender:
    """Recommend globally popular tracks not already in the query."""

    name = "popularity"

    def fit(self, X_train):
        """Compute popularity from training-only column sums."""
        counts = np.asarray(X_train.sum(axis=0)).ravel()
        tracks = np.arange(X_train.shape[1], dtype=np.int64)
        self._ranked_tracks = tracks[np.lexsort((tracks, -counts))]

    def recommend(self, query_rows, k=500):
        recs = np.full((query_rows.shape[0], k), PAD, dtype=np.int64)
        for i in range(query_rows.shape[0]):
            query_tracks = query_rows.indices[query_rows.indptr[i] : query_rows.indptr[i + 1]]
            mask = ~np.isin(self._ranked_tracks, query_tracks, assume_unique=True)
            picks = self._ranked_tracks[mask][:k]
            recs[i, : len(picks)] = picks
        return recs


class RandomRecommender:
    """Recommend random tracks not already in the query."""

    name = "random"

    def __init__(self, seed=SEED):
        self.seed = seed

    def fit(self, X_train):
        self._all_tracks = np.arange(X_train.shape[1], dtype=np.int64)

    def recommend(self, query_rows, k=500):
        rng = np.random.default_rng(self.seed)
        recs = np.full((query_rows.shape[0], k), PAD, dtype=np.int64)
        for i in range(query_rows.shape[0]):
            query_tracks = query_rows.indices[query_rows.indptr[i] : query_rows.indptr[i + 1]]
            mask = ~np.isin(self._all_tracks, query_tracks, assume_unique=True)
            candidates = self._all_tracks[mask]
            n_pick = min(k, len(candidates))
            if n_pick:
                recs[i, :n_pick] = rng.choice(candidates, size=n_pick, replace=False)
        return recs


def make_recommender(method, seed=SEED):
    """Factory for baseline recommenders."""
    if method == "popularity":
        return PopularityRecommender()
    if method == "random":
        return RandomRecommender(seed=seed)
    raise ValueError(f"unknown baseline method: {method}")
