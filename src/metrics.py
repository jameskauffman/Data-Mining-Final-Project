"""Evaluation metrics for playlist recovery (plan.md section 5).

Notation for one test playlist: H is its set of hidden tracks, and R is the ranked
list of K recommended track indices, best first. Lists shorter than K are padded
with PAD (-1); padding never counts as a hit.

    Recall@K     = |R and H| / |H|
    R-precision  = |top |H| of R and H| / |H|
    NDCG@K       = DCG / ideal DCG, with gain 1 for a hit at rank i, discounted by
                   1 / log2(i + 1); the ideal puts min(|H|, K) hits at the top
    Hit rate@K   = 1 if any hidden track is in R, else 0
"""

import numpy as np

from .split import SEED

PAD = -1
METRICS = ("recall", "r_precision", "ndcg", "hit_rate")


def recall_at_k(ranked, hidden):
    """Fraction of hidden tracks that appear anywhere in the ranked list."""
    return np.isin(ranked, hidden).sum() / len(hidden)


def r_precision(ranked, hidden):
    """Fraction of hidden tracks found in the first |H| positions of the list."""
    top = ranked[:len(hidden)]
    return np.isin(top, hidden).sum() / len(hidden)


def ndcg_at_k(ranked, hidden):
    """Normalized discounted cumulative gain with binary relevance.

    A hit at rank i (1 = best) is worth 1 / log2(i + 1), so early hits count more.
    Dividing by the best possible score (all hidden tracks at the top) puts the
    result between 0 and 1.
    """
    hits = np.isin(ranked, hidden)
    discounts = 1.0 / np.log2(np.arange(2, len(ranked) + 2))
    dcg = discounts[hits].sum()
    ideal_dcg = discounts[:min(len(hidden), len(ranked))].sum()
    return dcg / ideal_dcg


def hit_rate_at_k(ranked, hidden):
    """1.0 if at least one hidden track is in the list, else 0.0."""
    return float(np.isin(ranked, hidden).any())


def _check_no_duplicates(recs):
    """Raise if any row recommends the same track twice (padding excluded).

    Duplicates would let a recommender count one hidden track more than once.
    Sorting each row puts equal values next to each other, so comparing
    neighbors finds them.
    """
    s = np.sort(recs, axis=1)
    dup = (s[:, 1:] == s[:, :-1]) & (s[:, 1:] != PAD)
    if dup.any():
        row = int(np.flatnonzero(dup.any(axis=1))[0])
        raise ValueError(f"row {row} of recommendations has duplicate tracks")


def per_playlist_metrics(recs, hidden):
    """Compute every metric for every test playlist.

    recs: int array (n_queries, K), row i ranks tracks for test playlist i.
    hidden: list of n_queries int arrays, the hidden tracks of each playlist.
    Returns a dict mapping each name in METRICS to a float array of length n_queries.
    """
    recs = np.asarray(recs)
    if recs.ndim != 2 or recs.shape[0] != len(hidden):
        raise ValueError("recs must have shape (len(hidden), K)")
    if any(len(h) == 0 for h in hidden):
        raise ValueError("every test playlist needs at least one hidden track")
    _check_no_duplicates(recs)

    funcs = {"recall": recall_at_k, "r_precision": r_precision,
             "ndcg": ndcg_at_k, "hit_rate": hit_rate_at_k}
    return {name: np.array([f(r, h) for r, h in zip(recs, hidden)], dtype=float)
            for name, f in funcs.items()}


def bootstrap_ci(values, n_boot=1000, alpha=0.05, seed=SEED):
    """Mean of values with a percentile bootstrap (1 - alpha) confidence interval.

    Resample the test playlists with replacement n_boot times, take the mean of
    each resample, and report the alpha/2 and 1 - alpha/2 percentiles of those
    means. Returns (mean, low, high).
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(values)
    boot_means = np.empty(n_boot)
    for b in range(n_boot):
        sample = rng.integers(0, n, size=n)
        boot_means[b] = values[sample].mean()
    low, high = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return values.mean(), low, high


def summarize(recs, hidden, n_boot=1000, seed=SEED):
    """Mean and 95 percent CI of every metric, as a flat dict for one results row.

    Keys look like recall_mean, recall_ci_low, recall_ci_high.
    """
    per = per_playlist_metrics(recs, hidden)
    row = {}
    for name in METRICS:
        mean, low, high = bootstrap_ci(per[name], n_boot=n_boot, seed=seed)
        row[f"{name}_mean"] = mean
        row[f"{name}_ci_low"] = low
        row[f"{name}_ci_high"] = high
    return row


def assert_valid_recommendations(recs, query_rows, k=None):
    """Raise AssertionError if recs breaks the Recommender contract (plan.md section 4).

    Checks: integer array of shape (n_queries, k), values are track indices or PAD,
    no duplicate tracks in a row, and no track that is already in the query.
    """
    recs = np.asarray(recs)
    n_queries, n_tracks = query_rows.shape
    if not np.issubdtype(recs.dtype, np.integer):
        raise AssertionError(f"recommendations must be integers, got {recs.dtype}")
    if recs.ndim != 2 or recs.shape[0] != n_queries:
        raise AssertionError(f"expected shape ({n_queries}, k), got {recs.shape}")
    if k is not None and recs.shape[1] != k:
        raise AssertionError(f"expected k={k} columns, got {recs.shape[1]}")
    if recs.size and (recs.min() < PAD or recs.max() >= n_tracks):
        raise AssertionError("recommendations contain out-of-range track indices")
    try:
        _check_no_duplicates(recs)
    except ValueError as e:
        raise AssertionError(str(e)) from None
    for i in range(n_queries):
        query_tracks = query_rows.indices[query_rows.indptr[i]:query_rows.indptr[i + 1]]
        if np.isin(recs[i], query_tracks).any():
            raise AssertionError(f"row {i} recommends tracks already in the query")
