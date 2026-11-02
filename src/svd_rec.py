"""Truncated SVD recommender (plan.md method C).

Idea (M4D ch. 7, Best Rank-k Approximation): the playlist-by-track matrix A has a best
rank-k approximation A_k = U_k S_k V_k^T. If playlists are built around a few themes
(mood, activity, era), a small k keeps most of A and the rows of V_k^T act like those themes.

To recommend songs for a playlist q, project it onto the top k directions and back:
scores = q V_k V_k^T. Songs that fit the playlist's themes get high scores.

V_k comes from the power method (M4D 7.4): repeat u = A^T (A u) to find the top right
singular vector, factor it out, then repeat for the next one. scipy's svds does the same
job much faster, so method="scipy" is there to check our answer and to compare speed.
"""

import numpy as np
from scipy.sparse.linalg import svds

from .metrics import PAD
from .split import SEED


def power_method_svd(A, k, q=100, seed=SEED):
    """Top k singular values and right singular vectors of A, using the power method.

    We never build A^T A since it would be tracks x tracks. Each step is A^T (A u) instead.
    After finding v_j we remove its direction from every later vector (deflation), which
    is the same as running the power method on A_j = A - A v_j v_j^T.
    Returns s (k,) and V (k, d), where row j of V is v_j.
    """
    rng = np.random.default_rng(seed)
    d = A.shape[1]
    V = np.zeros((k, d))
    s = np.zeros(k)
    for j in range(k):
        u = rng.standard_normal(d)
        for _ in range(q):
            u = A.T @ (A @ u)
            u -= V[:j].T @ (V[:j] @ u)  # deflation: take out v_1 ... v_(j-1)
            u /= np.linalg.norm(u)
        V[j] = u
        s[j] = np.linalg.norm(A @ u)  # sigma_j = ||A v_j||
    return s, V


class TruncatedSVDRecommender:
    """Recommend songs from the rank-k reconstruction q V_k V_k^T."""

    name = "svd"

    def __init__(self, rank=64, method="power", n_iter=100, seed=SEED):
        if method not in ("power", "scipy"):
            raise ValueError(f"method must be 'power' or 'scipy', got {method}")
        self.rank = rank
        self.method = method
        self.n_iter = n_iter
        self.seed = seed

    def fit(self, X_train):
        # Songs that no training playlist has (or that the rare-track filter removed)
        # can never get a score, so only keep the columns that are actually used.
        counts = np.asarray(X_train.sum(axis=0)).ravel()
        self.cols = np.flatnonzero(counts)
        A = X_train[:, self.cols].astype(np.float64)

        if self.method == "power":
            s, V = power_method_svd(A, self.rank, q=self.n_iter, seed=self.seed)
        else:
            _, s, V = svds(A, k=self.rank, random_state=self.seed)
            order = np.argsort(s)[::-1]  # svds returns them smallest first
            s, V = s[order], V[order]
        self.singular_values = s
        self.V = V  # (rank, number of kept songs), this is V_k^T

    def recommend(self, query_rows, k=500):
        Q = query_rows[:, self.cols]
        recs = np.full((Q.shape[0], k), PAD, dtype=np.int64)
        # Do 100 playlists at a time so the dense score matrix stays small.
        for start in range(0, Q.shape[0], 100):
            Qb = Q[start:start + 100]
            scores = (Qb @ self.V.T) @ self.V  # project onto the top k directions and back
            rows, cols = Qb.nonzero()
            scores[rows, cols] = -np.inf  # can't recommend a song already in the playlist
            for i in range(scores.shape[0]):
                top = np.argsort(-scores[i], kind="stable")[:k]
                top = top[np.isfinite(scores[i, top])]
                recs[start + i, :len(top)] = self.cols[top]
        return recs
