import numpy as np
import pytest

from src.metrics import (
    METRICS, PAD, assert_valid_recommendations, bootstrap_ci, ndcg_at_k,
    per_playlist_metrics, r_precision, recall_at_k, summarize,
)
from src.split import build_queries, build_train, make_split

K = 500


def padded(tracks, k=K):
    """A ranked list of k slots: the given tracks first, then PAD."""
    row = np.full(k, PAD, dtype=np.int64)
    row[:len(tracks)] = tracks
    return row


@pytest.fixture
def split_and_queries(X):
    split = make_split(X, n_test=50)
    queries = build_queries(build_train(X, split), split)
    return split, queries


def test_perfect_recommender_scores_one(split_and_queries):
    split, queries = split_and_queries
    recs = np.stack([padded(h) for h in split.hidden])
    assert_valid_recommendations(recs, queries, k=K)
    per = per_playlist_metrics(recs, split.hidden)
    for name in METRICS:
        assert np.allclose(per[name], 1.0), name
    row = summarize(recs, split.hidden)
    assert row["recall_mean"] == 1.0
    assert row["recall_ci_low"] == row["recall_ci_high"] == 1.0


def test_empty_recommender_scores_zero(split_and_queries):
    split, queries = split_and_queries
    recs = np.full((len(split.hidden), K), PAD, dtype=np.int64)
    assert_valid_recommendations(recs, queries, k=K)
    per = per_playlist_metrics(recs, split.hidden)
    for name in METRICS:
        assert np.allclose(per[name], 0.0), name


def test_wrong_tracks_score_zero():
    hidden = [np.array([0, 1])]
    recs = padded([5, 6, 7], k=10)[None, :]
    per = per_playlist_metrics(recs, hidden)
    for name in METRICS:
        assert per[name][0] == 0.0, name


def test_hand_worked_example():
    # Hidden {3, 7}. Ranked list: 5, 3, 9, 7. Hits at ranks 2 and 4.
    ranked = padded([5, 3, 9, 7], k=10)
    hidden = np.array([3, 7])
    assert recall_at_k(ranked, hidden) == 1.0
    assert r_precision(ranked, hidden) == 0.5  # top 2 is [5, 3], one hit
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    ideal = 1 / np.log2(2) + 1 / np.log2(3)
    assert ndcg_at_k(ranked, hidden) == pytest.approx(dcg / ideal)


def test_partial_recall_and_hit_rate():
    hidden = [np.array([1, 2, 3, 4]), np.array([8])]
    recs = np.stack([padded([1, 9], k=10), padded([9], k=10)])
    per = per_playlist_metrics(recs, hidden)
    assert per["recall"].tolist() == [0.25, 0.0]
    assert per["hit_rate"].tolist() == [1.0, 0.0]


def test_ndcg_when_more_hidden_than_k():
    # Ideal DCG uses only min(|H|, K) slots, so a full list of hits scores 1.
    ranked = np.array([0, 1, 2])
    assert ndcg_at_k(ranked, np.arange(10)) == pytest.approx(1.0)


def test_duplicate_recommendations_rejected():
    hidden = [np.array([1])]
    recs = np.array([[1, 1, PAD]])
    with pytest.raises(ValueError):
        per_playlist_metrics(recs, hidden)


def test_empty_hidden_set_rejected():
    with pytest.raises(ValueError):
        per_playlist_metrics(np.array([[1, 2]]), [np.array([], dtype=int)])


def test_bootstrap_ci():
    assert bootstrap_ci(np.full(100, 0.3)) == pytest.approx((0.3, 0.3, 0.3))
    values = np.random.default_rng(2026).random(500)
    mean, low, high = bootstrap_ci(values)
    assert low < mean < high
    assert bootstrap_ci(values) == bootstrap_ci(values)  # seeded, so repeatable
    # True mean of uniform(0, 1) is 0.5 and should land inside a 95 percent CI.
    assert low < 0.5 < high


def test_valid_recommendations_checks(split_and_queries):
    split, queries = split_and_queries
    n = queries.shape[0]
    good = np.stack([padded(h) for h in split.hidden])
    with pytest.raises(AssertionError):  # recommends a track already in the query
        bad = good.copy()
        bad[0, -1] = queries.indices[queries.indptr[0]]
        assert_valid_recommendations(bad, queries)
    with pytest.raises(AssertionError):  # duplicate track
        bad = good.copy()
        bad[0, 1] = bad[0, 0]
        assert_valid_recommendations(bad, queries)
    with pytest.raises(AssertionError):  # wrong number of rows
        assert_valid_recommendations(good[: n - 1], queries)
    with pytest.raises(AssertionError):  # wrong k
        assert_valid_recommendations(good, queries, k=K + 1)
    with pytest.raises(AssertionError):  # floats instead of track indices
        assert_valid_recommendations(good.astype(float), queries)
    with pytest.raises(AssertionError):  # track index past the vocabulary
        bad = good.copy()
        bad[0, -1] = queries.shape[1]
        assert_valid_recommendations(bad, queries)
