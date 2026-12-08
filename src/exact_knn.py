"""Exact Jaccard nearest-neighbor recommender (docs/minhash_plan.md, task M4).

This is MinHash/LSH with the approximation taken out: the neighbors are the
n_neighbors training playlists with the highest *true* Jaccard similarity to the
query, instead of LSH bucket-mates ranked by *estimated* Jaccard. The voting step is
inherited from MinHashLSHRecommender unchanged, so the only difference between the
two methods is how neighbors are found. Comparing them answers the research question
"do cheap set sketches keep up?" directly.

How the exact Jaccard is computed for one query q (a set of track indices):
* fit() stores, for every track, the sorted list of training playlists that contain
  it (the transpose of X_train, an "inverted index").
* |q and x| for every playlist x = how many of q's tracks x contains. Concatenating
  the playlist lists of q's tracks and counting how often each playlist appears
  (np.bincount) gives exactly that.
* |q or x| = |q| + |x| - |q and x|, so Jaccard = inter / union.
Only playlists that share at least one track with q have Jaccard > 0, so only those
are ever candidates.
"""

import numpy as np

from .minhash_lsh import MinHashLSHRecommender


def top_n_by_score(rows, scores, n):
    """The n entries with the highest score, ties to the lower row; best first.

    Uses np.partition to find the n-th best score, so only the entries at or above it
    are fully sorted (sorting every candidate would be slow at 1M playlists).
    Returns (rows, scores) of length min(n, len(rows)).
    """
    if n is not None and len(rows) > n:
        kth = np.partition(scores, len(scores) - n)[len(scores) - n]
        keep = scores >= kth
        rows, scores = rows[keep], scores[keep]
    order = np.lexsort((rows, -scores))
    if n is not None:
        order = order[:n]
    return rows[order], scores[order]


class ExactJaccardKNNRecommender(MinHashLSHRecommender):
    """Vote from the n_neighbors playlists with the highest exact Jaccard.

    Knobs: n_neighbors (how many neighbors vote), weight_power (vote = Jaccard ** p).
    Same Recommender interface and the same -1 padding and tie rules as MinHash.

    Note: a test playlist's own row (with its hidden tracks removed) is in X_train, so
    it is its own best neighbor (Jaccard 1). It only votes for tracks already in the
    query, which recommend() drops, so it cannot leak anything; it just uses up one
    neighbor slot, exactly as it does for MinHash/LSH.
    """

    name = "exact_knn"

    def __init__(self, n_neighbors=50, weight_power=1.0):
        # Deliberately not calling MinHashLSHRecommender.__init__: no hashes here.
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1")
        self.n_neighbors = n_neighbors
        self.weight_power = weight_power
        # recommend() caps neighbors with max_candidates; here that is n_neighbors.
        self.max_candidates = n_neighbors

    def fit(self, X_train):
        """Store the training matrix, row sizes, and the track -> playlists index."""
        X_train = X_train.tocsr()
        self.X_train = X_train
        self.row_sizes = np.diff(X_train.indptr).astype(np.int64)
        XT = X_train.T.tocsr()  # row j = the playlists containing track j
        XT.sort_indices()
        self.track_indptr = XT.indptr.astype(np.int64)
        self.track_rows = XT.indices.astype(np.int32)
        self.n_rows = X_train.shape[0]

    def jaccard_all(self, query_tracks):
        """(rows, jaccard) for every training playlist sharing a track with the query.

        rows is sorted. Playlists with Jaccard 0 are left out.
        """
        query_tracks = np.asarray(query_tracks, dtype=np.int64)
        if len(query_tracks) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        starts = self.track_indptr[query_tracks]
        ends = self.track_indptr[query_tracks + 1]
        postings = np.concatenate([self.track_rows[s:e] for s, e in zip(starts, ends)])
        if len(postings) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        inter = np.bincount(postings, minlength=self.n_rows)
        rows = np.flatnonzero(inter)
        inter = inter[rows].astype(np.float64)
        union = len(query_tracks) + self.row_sizes[rows] - inter
        return rows.astype(np.int64), inter / union

    def neighbors(self, query_tracks):
        """The n_neighbors rows with the highest exact Jaccard, and their Jaccard.

        Overrides the LSH lookup; recommend() (inherited) does the voting.
        """
        rows, jac = self.jaccard_all(query_tracks)
        self._raw_candidate_count = len(rows)
        return top_n_by_score(rows, jac, self.n_neighbors)

    def index_size_mb(self):
        """Size of the track -> playlists index plus the row sizes, in MB.

        The training matrix itself is not counted (every method keeps or reads it).
        """
        n_bytes = self.track_indptr.nbytes + self.track_rows.nbytes + self.row_sizes.nbytes
        return n_bytes / 1e6
