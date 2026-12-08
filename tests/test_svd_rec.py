"""Tests for the truncated SVD recommender (plan.md task T9)."""

import numpy as np
import scipy.sparse as sp

from src.metrics import PAD
from src.svd_rec import TruncatedSVDRecommender, idf_weights, power_method_svd, top_k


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
