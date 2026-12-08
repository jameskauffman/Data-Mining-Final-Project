"""Truncated SVD recommender (plan.md method C).

Idea (M4D ch. 7, Best Rank-k Approximation): the playlist-by-track matrix A has a best
rank-k approximation A_k = U_k S_k V_k^T. If playlists are built around a few themes
(mood, activity, era), a small k keeps most of A and the rows of V_k^T act like those themes.

To recommend songs for a playlist q, project it onto the top k directions and back:
scores = q V_k V_k^T. Songs that fit the playlist's themes get high scores.

V_k comes from the power method (M4D 7.4): repeat u = A^T (A u) to find the top right
singular vector, factor it out, then repeat for the next one. method="scipy" finds the same
eigenvectors of A^T A with scipy's eigsh (ARPACK), which is much faster, so it checks our
answer and is what the big runs use.

weighting="idf" scales each song's column by log(N / number of playlists with it) before
the SVD, so huge hits don't take over the first themes. rescale=True divides the scores
back by the same weights, so the ranking isn't pushed toward rare songs on purpose.

neighbors=m switches to the kNN variant (Jeff's idea). Every training playlist a becomes the
k numbers a V_k^T (its row of U_k S_k). A query is embedded the same way, its m most similar
training playlists by cosine are found by brute force, and each of their songs gets a vote
equal to that playlist's similarity (negatives count as 0), like the MinHash method's voting.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh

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
    V = np.zeros((k, d), dtype=A.dtype)  # float32 A gives float32 vectors, half the memory
    s = np.zeros(k)
    for j in range(k):
        u = rng.standard_normal(d).astype(A.dtype)
        for _ in range(q):
            u = A.T @ (A @ u)
            u -= V[:j].T @ (V[:j] @ u)  # deflation: take out v_1 ... v_(j-1)
            u /= np.linalg.norm(u)
        V[j] = u
        s[j] = np.linalg.norm(A @ u)  # sigma_j = ||A v_j||
    return s, V


def scipy_svd(A, k, seed=SEED, ncv=None):
    """Top k singular values and right singular vectors of A, using scipy's eigsh.

    Same fact as the power method: the right singular vectors of A are the eigenvectors of
    A^T A, and we only ever multiply by A and A^T. ARPACK just converges much faster.
    We don't call scipy's svds because after this step it also builds A V (1M x k) and runs
    a dense SVD on it, which runs out of memory at 1M and isn't needed to recommend.
    ncv is how many vectors ARPACK keeps while it works (scipy's default is 2k + 1). Fewer
    means less memory but more steps; the answer it converges to is the same.
    Returns s (k,) and V (k, d), largest first, like power_method_svd.
    """
    d = A.shape[1]
    AtA = LinearOperator((d, d), matvec=lambda u: A.T @ (A @ u), dtype=A.dtype)
    v0 = np.random.default_rng(seed).standard_normal(d).astype(A.dtype)
    eigvals, eigvecs = eigsh(AtA, k=k, v0=v0, ncv=ncv)
    # eigsh returns them smallest first. Flipping is a view, not a copy (1.2 GB at k=256, 1M).
    if np.all(np.diff(eigvals) >= 0):
        eigvals, V = eigvals[::-1], eigvecs[:, ::-1].T
    else:
        order = np.argsort(eigvals)[::-1]
        eigvals, V = eigvals[order], eigvecs[:, order].T
    # sigma_j^2 is the j-th eigenvalue of A^T A
    return np.sqrt(np.maximum(eigvals, 0)), V


def idf_weights(A):
    """log(N / n_j) for every column, where n_j is how many rows of A have song j.

    Comes from the training matrix only, so hidden songs never affect the weights.
    A song in every playlist gets weight 0, a song in one playlist gets log N.
    """
    counts = np.bincount(A.indices, minlength=A.shape[1])
    return np.log(A.shape[0] / counts)


def top_k(scores, k):
    """Indices of the k largest scores, best first, ties going to the lower index.

    Same answer as np.argsort(-scores, kind="stable")[:k], but only the songs that can
    make the top k get fully sorted, which matters when there are 600k songs.
    """
    if k >= len(scores):
        return np.argsort(-scores, kind="stable")
    cut = np.partition(scores, -k)[-k]  # the k-th largest score
    cand = np.flatnonzero(scores >= cut)  # keep every tie at the cut so nothing is lost
    return cand[np.argsort(-scores[cand], kind="stable")][:k]


def unit_rows(E):
    """Scale every row of E to length 1, in place, so a dot product is the cosine.

    A row of all zeros (an empty playlist) stays all zeros, so it is similar to nothing.
    """
    lengths = np.linalg.norm(E, axis=1)
    lengths[lengths == 0] = 1
    E /= lengths[:, None].astype(E.dtype)
    return E


def vote(X, nbrs, sims, query_tracks, k):
    """Top k songs from the neighbor playlists nbrs (rows of X), best first.

    Each neighbor gives every one of its songs a vote equal to its similarity, with
    negative similarities counted as 0. Songs already in the query and songs with no
    positive votes are dropped. Ties go to the lower song index.
    """
    sub = X[nbrs]
    votes = np.repeat(np.maximum(sims, 0), np.diff(sub.indptr))
    tracks, which = np.unique(sub.indices, return_inverse=True)
    scores = np.bincount(which, weights=votes, minlength=len(tracks))
    keep = ~np.isin(tracks, query_tracks) & (scores > 0)
    tracks, scores = tracks[keep], scores[keep]
    return tracks[np.lexsort((tracks, -scores))[:k]]


class TruncatedSVDRecommender:
    """Recommend songs from the rank-k reconstruction q V_k V_k^T, or, with neighbors=m,
    by votes from the m training playlists closest to q in the k-dim SVD space."""

    name = "svd"

    def __init__(self, rank=64, method="power", n_iter=100, weighting="none",
                 rescale=False, ncv=None, dtype="float64", neighbors=None, seed=SEED):
        if method not in ("power", "scipy"):
            raise ValueError(f"method must be 'power' or 'scipy', got {method}")
        if weighting not in ("none", "idf"):
            raise ValueError(f"weighting must be 'none' or 'idf', got {weighting}")
        self.rank = rank
        self.method = method
        self.n_iter = n_iter
        self.weighting = weighting
        self.rescale = rescale
        self.ncv = ncv
        if dtype not in ("float32", "float64"):
            raise ValueError(f"dtype must be 'float32' or 'float64', got {dtype}")
        self.dtype = dtype
        if neighbors is not None and neighbors < 1:
            raise ValueError(f"neighbors must be at least 1, got {neighbors}")
        self.neighbors = neighbors  # None means plain SVD
        self.seed = seed

    def fit(self, X_train):
        # Songs that no training playlist has (or that the rare-track filter removed)
        # can never get a score, so only keep the columns that are actually used.
        counts = np.bincount(X_train.indices, minlength=X_train.shape[1])
        self.cols = np.flatnonzero(counts)
        # Renumber the kept columns 0, 1, 2, ... while making the copy we factor. Same matrix
        # as X_train[:, self.cols].astype(dtype), but one copy instead of two, which is what
        # lets the 1M run fit in memory. float32 halves it again (for an 8 GB laptop).
        new_col = np.full(X_train.shape[1], -1, dtype=np.int32)
        new_col[self.cols] = np.arange(len(self.cols), dtype=np.int32)
        A = sp.csr_matrix((X_train.data.astype(self.dtype), new_col[X_train.indices],
                           X_train.indptr.copy()), shape=(X_train.shape[0], len(self.cols)))

        # Same weights go on the queries in recommend, so both live in the same space.
        self.weights = np.ones(len(self.cols))
        if self.weighting == "idf":
            self.weights = idf_weights(A)
            A.data *= self.weights[A.indices]  # scale column j by its weight, in place

        if self.method == "power":
            s, V = power_method_svd(A, self.rank, q=self.n_iter, seed=self.seed)
        else:
            s, V = scipy_svd(A, self.rank, seed=self.seed, ncv=self.ncv)
        self.singular_values = s
        self.V = V  # (rank, number of kept songs), this is V_k^T

        if self.neighbors is not None:
            # Every training playlist as k numbers: a V_k^T, which is its row of U_k S_k.
            # (playlists x k), so 1 GB at 1M with k = 256 in float32.
            self.E = unit_rows(A @ V.T)
            self.X_train = X_train  # the 0/1 rows the neighbors vote with

    def embed(self, Q):
        """The queries (already cut to self.cols) as unit-length rows of q V_k^T."""
        Qw = (Q @ sp.diags(self.weights)).astype(self.V.dtype)  # same weights as the fit
        return unit_rows(Qw @ self.V.T)

    def recommend_knn(self, query_rows, k=500):
        Q = query_rows[:, self.cols].tocsr()
        recs = np.full((Q.shape[0], k), PAD, dtype=np.int64)
        # Similarities are (batch x training playlists), so again about 20M numbers at once.
        batch = max(1, min(100, 20_000_000 // self.E.shape[0]))
        for start in range(0, Q.shape[0], batch):
            sims = self.embed(Q[start:start + batch]) @ self.E.T  # cosine to every playlist
            for i in range(sims.shape[0]):
                q = query_rows[start + i]
                nbrs = top_k(sims[i], self.neighbors)  # brute force: look at every playlist
                top = vote(self.X_train, nbrs, sims[i, nbrs], q.indices, k)
                recs[start + i, :len(top)] = top
        return recs

    def recommend(self, query_rows, k=500):
        if self.neighbors is not None:
            return self.recommend_knn(query_rows, k)
        Q = query_rows[:, self.cols].tocsr()
        recs = np.full((Q.shape[0], k), PAD, dtype=np.int64)
        # The dense score matrix is (batch x songs), so keep it at about 20M numbers
        # (160 MB). That's 100 playlists at 100k and about 30 at 1M.
        batch = max(1, min(100, 20_000_000 // len(self.cols)))
        for start in range(0, Q.shape[0], batch):
            Qb = Q[start:start + batch]
            # Same weights the SVD was fit on, in V's type so numpy doesn't convert all of V
            # to float64 on every batch (a 1.2 GB copy at 1M with float32).
            Qw = (Qb @ sp.diags(self.weights)).astype(self.V.dtype)
            scores = (Qw @ self.V.T) @ self.V  # project onto the top k directions and back
            if self.rescale:
                # Back to the 0/1 scale. A weight of 0 means the song is in every
                # training playlist, so it gets a score of 0 instead of dividing by 0.
                scores = np.divide(scores, self.weights, out=np.zeros_like(scores),
                                   where=self.weights > 0)
            rows, cols = Qb.nonzero()
            scores[rows, cols] = -np.inf  # can't recommend a song already in the playlist
            for i in range(scores.shape[0]):
                top = top_k(scores[i], k)
                top = top[np.isfinite(scores[i, top])]
                recs[start + i, :len(top)] = self.cols[top]
        return recs
