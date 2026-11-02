"""Tests for the truncated SVD recommender (plan.md task T9)."""

import numpy as np
import scipy.sparse as sp

from src.metrics import PAD
from src.svd_rec import TruncatedSVDRecommender, power_method_svd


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
