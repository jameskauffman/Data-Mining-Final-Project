"""Tests for the truncated SVD recommender (plan.md task T9)."""

import numpy as np
import scipy.sparse as sp

from src.metrics import PAD
import pytest

from src.svd_rec import (TruncatedSVDRecommender, idf_weights, power_method_svd, top_k,
                         unit_rows, vote)


def theme_playlists(n=600, n_themes=6, songs_per_theme=40, length=15, seed=0):
    """Each playlist picks one theme and takes all its songs from that theme.
    The last 25 columns are never used, like songs the rare-track filter removed."""
    rng = np.random.default_rng(seed)
    n_songs = n_themes * songs_per_theme + 25
    rows, cols, themes = [], [], []
    for i in range(n):
        t = rng.integers(n_themes)
        songs = t * songs_per_theme + rng.choice(songs_per_theme, length, replace=False)
        rows += [i] * length
        cols += songs.tolist()
        themes.append(t)
    X = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n_songs))
    X.sort_indices()
    return X, np.array(themes), songs_per_theme


def test_power_method_matches_scipy():
    X, _, _ = theme_playlists()
    s_power, _ = power_method_svd(X, 6)
    s_scipy = np.sort(sp.linalg.svds(X, k=6, random_state=0)[1])[::-1]
    assert np.allclose(s_power, s_scipy, rtol=1e-3)


def test_follows_recommender_rules():
    X, _, _ = theme_playlists()
    model = TruncatedSVDRecommender(rank=6)
    model.fit(X)
    recs = model.recommend(X[:50], k=30)
    assert recs.shape == (50, 30)
    for i in range(50):
        row = recs[i][recs[i] != PAD]
        assert len(set(row)) == len(row)  # no song twice
        assert not np.isin(row, X[i].indices).any()  # nothing already in the playlist
        assert row.max() < 6 * 40  # never an unused column


def test_pads_when_not_enough_songs():
    X, _, _ = theme_playlists()
    model = TruncatedSVDRecommender(rank=6)
    model.fit(X)
    recs = model.recommend(X[:5], k=len(model.cols) + 50)
    for i in range(5):
        assert (recs[i] == PAD).sum() == 50 + X[i].nnz


def test_recommends_songs_from_the_same_theme():
    X, themes, per = theme_playlists()
    for method in ("power", "scipy"):
        model = TruncatedSVDRecommender(rank=6, method=method)
        model.fit(X)
        recs = model.recommend(X[:100], k=per - 15)
        same_theme = np.mean([(recs[i] // per == themes[i]).mean() for i in range(100)])
        assert same_theme > 0.95, method


def test_top_k_matches_a_full_sort():
    rng = np.random.default_rng(1)
    scores = rng.integers(0, 20, 5000).astype(float)  # lots of ties
    scores[rng.choice(5000, 300, replace=False)] = -np.inf
    for k in (1, 10, 500, 4800, 6000):
        assert np.array_equal(top_k(scores, k), np.argsort(-scores, kind="stable")[:k])


def test_idf_weights_use_playlist_counts():
    A = sp.csr_matrix(np.array([[1, 1, 0], [1, 0, 0], [1, 0, 1], [1, 1, 0]], dtype=float))
    assert np.allclose(idf_weights(A), np.log([4 / 4, 4 / 2, 4 / 1]))


def test_idf_still_recommends_songs_from_the_same_theme():
    X, themes, per = theme_playlists()
    for rescale in (False, True):
        model = TruncatedSVDRecommender(rank=6, method="scipy", weighting="idf", rescale=rescale)
        model.fit(X)
        recs = model.recommend(X[:100], k=per - 15)
        same_theme = np.mean([(recs[i] // per == themes[i]).mean() for i in range(100)])
        assert same_theme > 0.95, rescale


def test_idf_never_recommends_a_song_in_every_playlist():
    """That song gets weight 0, so it must still be caught as already in the playlist."""
    X, _, _ = theme_playlists()
    X = sp.hstack([X, np.ones((X.shape[0], 1))]).tocsr()
    everywhere = X.shape[1] - 1
    for rescale in (False, True):
        model = TruncatedSVDRecommender(rank=6, method="scipy", weighting="idf", rescale=rescale)
        model.fit(X)
        recs = model.recommend(X[:50], k=40)
        assert not (recs == everywhere).any()
        for i in range(50):
            row = recs[i][recs[i] != PAD]
            assert not np.isin(row, X[i].indices).any()


def test_float32_gives_the_same_recommendations():
    X, _, per = theme_playlists()
    recs = {}
    for dtype in ("float64", "float32"):
        for method in ("power", "scipy"):
            model = TruncatedSVDRecommender(rank=6, method=method, weighting="idf", dtype=dtype)
            model.fit(X)
            assert model.V.dtype == dtype
            recs[dtype, method] = model.recommend(X[:50], k=per - 15)
    same = np.mean([len(set(recs["float64", "scipy"][i]) & set(recs["float32", m][i])) / (per - 15)
                    for i in range(50) for m in ("power", "scipy")])
    assert same > 0.95


# kNN in SVD space (neighbors=m)

def test_unit_rows_gives_length_one_and_keeps_zero_rows():
    E = np.array([[3.0, 4.0], [0.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    out = unit_rows(E)
    assert out is E  # in place, no copy
    assert np.allclose(E, [[0.6, 0.8], [0, 0], [-1, 0]])
    assert E.dtype == np.float32


def test_vote_sums_similarities_and_drops_query_songs():
    # playlist 0 has songs 0, 1, 2; playlist 1 has 1, 3; playlist 2 has 3, 4
    X = sp.csr_matrix(np.array([[1, 1, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 1, 1]], dtype=float))
    top = vote(X, np.array([0, 1, 2]), np.array([0.5, 0.4, -0.9]), np.array([0]), k=10)
    # song 1: 0.5 + 0.4, song 2: 0.5, song 3: 0.4 (playlist 2's -0.9 counts as 0),
    # song 4 only has a 0 vote so it is dropped, song 0 is in the query
    assert top.tolist() == [1, 2, 3]
    assert vote(X, np.array([0, 1]), np.array([0.5, 0.4]), np.array([0]), k=2).tolist() == [1, 2]


def test_vote_breaks_ties_by_lower_song():
    X = sp.csr_matrix(np.array([[0, 0, 1, 1, 1]], dtype=float))
    assert vote(X, np.array([0]), np.array([1.0]), np.array([], dtype=int), k=3).tolist() == [2, 3, 4]


def test_embed_puts_a_training_playlist_on_its_own_row():
    X, _, _ = theme_playlists()
    model = TruncatedSVDRecommender(rank=6, method="scipy", weighting="idf", neighbors=10)
    model.fit(X)
    Qe = model.embed(X[:20][:, model.cols].tocsr())
    assert np.allclose(Qe, model.E[:20], atol=1e-6)
    assert np.allclose(np.linalg.norm(model.E, axis=1), 1)


def test_knn_follows_recommender_rules():
    X, _, _ = theme_playlists()
    model = TruncatedSVDRecommender(rank=6, method="scipy", weighting="idf", neighbors=20)
    model.fit(X)
    recs = model.recommend(X[:50], k=30)
    assert recs.shape == (50, 30)
    for i in range(50):
        row = recs[i][recs[i] != PAD]
        assert len(set(row)) == len(row)
        assert not np.isin(row, X[i].indices).any()
        assert row.max() < 6 * 40


def test_knn_recommends_songs_from_the_same_theme():
    X, themes, per = theme_playlists()
    model = TruncatedSVDRecommender(rank=6, method="scipy", weighting="idf", neighbors=20)
    model.fit(X)
    recs = model.recommend(X[:100], k=per - 15)
    same_theme = np.mean([(recs[i][recs[i] != PAD] // per == themes[i]).mean() for i in range(100)])
    assert same_theme > 0.95


def test_knn_pads_when_neighbors_have_too_few_songs():
    X, _, _ = theme_playlists()
    model = TruncatedSVDRecommender(rank=6, method="scipy", neighbors=1)
    model.fit(X)
    # One neighbor has 15 songs, so a list of 100 has at least 85 pads (no fallback).
    recs = model.recommend(X[:20], k=100)
    assert ((recs == PAD).sum(axis=1) >= 85).all()


def test_knn_votes_only_with_training_rows():
    """The neighbors' songs come from the matrix given to fit, nothing else."""
    X, _, _ = theme_playlists()
    X_train = X.copy()
    X_train.data[X_train.indptr[1]:X_train.indptr[2]] = 0  # empty out playlist 1
    X_train.eliminate_zeros()
    model = TruncatedSVDRecommender(rank=6, method="scipy", neighbors=600)
    model.fit(X_train)
    assert model.X_train is X_train
    assert np.allclose(model.E[1], 0)  # an empty playlist is similar to nothing


def test_knn_rejects_zero_neighbors():
    with pytest.raises(ValueError):
        TruncatedSVDRecommender(neighbors=0)
