"""Tests for src/exact_knn.py and the helpers in notebooks/minhash_sanity.py (M4)."""

import json

import numpy as np
import pandas as pd
import pytest

from notebooks import minhash_sanity as ms
from src.exact_knn import ExactJaccardKNNRecommender, top_n_by_score
from src.metrics import PAD, assert_valid_recommendations
from src.minhash_lsh import exact_jaccard
from src.split import assert_no_leakage, build_queries, build_train, make_split
from tests.conftest import make_playlists


def _brute_jaccard(X, q_tracks):
    """Jaccard of a track set with every row, with Python sets."""
    q = set(q_tracks.tolist())
    out = np.zeros(X.shape[0])
    for r in range(X.shape[0]):
        x = set(X.indices[X.indptr[r]:X.indptr[r + 1]].tolist())
        if q | x:
            out[r] = len(q & x) / len(q | x)
    return out


def test_jaccard_all_matches_exact_jaccard_and_brute_force(X):
    knn = ExactJaccardKNNRecommender()
    knn.fit(X)
    for row in (0, 17, 123):
        tracks = X.indices[X.indptr[row]:X.indptr[row + 1]]
        rows, jac = knn.jaccard_all(tracks)
        ref = exact_jaccard(X, np.full(len(rows), row), rows)
        assert np.allclose(jac, ref)
        brute = _brute_jaccard(X, tracks)
        assert list(rows) == list(np.flatnonzero(brute > 0))
        assert np.allclose(jac, brute[rows])


def test_jaccard_all_empty_query(X):
    knn = ExactJaccardKNNRecommender()
    knn.fit(X)
    rows, jac = knn.jaccard_all(np.array([], dtype=np.int64))
    assert len(rows) == 0 and len(jac) == 0


def test_top_n_by_score_ties_go_to_lower_row():
    rows = np.array([9, 2, 5, 7, 1])
    scores = np.array([0.5, 0.5, 0.9, 0.5, 0.1])
    r, s = top_n_by_score(rows, scores, 3)
    assert list(r) == [5, 2, 7]
    assert list(s) == [0.9, 0.5, 0.5]
    r, _ = top_n_by_score(rows, scores, 10)
    assert list(r) == [5, 2, 7, 9, 1]


def test_neighbors_are_the_true_top_n(X):
    knn = ExactJaccardKNNRecommender(n_neighbors=7)
    knn.fit(X)
    tracks = X.indices[X.indptr[42]:X.indptr[42 + 1]]
    rows, jac = knn.neighbors(tracks)
    brute = _brute_jaccard(X, tracks)
    order = np.lexsort((np.arange(len(brute)), -brute))[:7]
    assert list(rows) == list(order)
    assert np.allclose(jac, brute[order])
    assert knn._raw_candidate_count == int((brute > 0).sum())


def test_recommend_is_valid_and_skips_query_tracks(X):
    split = make_split(X, n_test=20, min_len=10, seed=2026)
    X_train = build_train(X, split)
    assert_no_leakage(X_train, split)
    queries = build_queries(X_train, split)
    knn = ExactJaccardKNNRecommender(n_neighbors=30)
    knn.fit(X_train)
    recs = knn.recommend(queries, k=50)
    assert_valid_recommendations(recs, queries, k=50)
    for i in range(queries.shape[0]):
        q = queries.indices[queries.indptr[i]:queries.indptr[i + 1]]
        assert not np.isin(recs[i], q).any()
    assert set(knn.extra_stats) == {"frac_no_candidates", "mean_candidates",
                                    "median_candidates"}


def test_votes_are_sums_of_neighbor_jaccard_powers(X):
    knn = ExactJaccardKNNRecommender(n_neighbors=5, weight_power=2.0)
    knn.fit(X)
    q = X[[3]]
    tracks = q.indices
    rows, jac = knn.neighbors(tracks)
    scores = {}
    for r, w in zip(rows, jac):
        for t in X.indices[X.indptr[r]:X.indptr[r + 1]]:
            if t not in tracks:
                scores[t] = scores.get(t, 0.0) + w ** 2
    expected = sorted(scores, key=lambda t: (-scores[t], t))[:10]
    recs = knn.recommend(q, k=10)[0]
    got = [t for t in recs if t != PAD]
    assert got == expected


def test_weight_power_changes_ranking_on_some_query():
    X = make_playlists(n_rows=200, n_tracks=150, min_len=10, max_len=40)
    a = ExactJaccardKNNRecommender(n_neighbors=40, weight_power=1.0)
    b = ExactJaccardKNNRecommender(n_neighbors=40, weight_power=3.0)
    a.fit(X)
    b.fit(X)
    q = X[:30]
    assert (a.recommend(q, k=40) != b.recommend(q, k=40)).any()


def test_bad_n_neighbors_raises():
    with pytest.raises(ValueError):
        ExactJaccardKNNRecommender(n_neighbors=0)


def test_index_size_counts_the_inverted_index(X):
    knn = ExactJaccardKNNRecommender()
    knn.fit(X)
    assert knn.index_size_mb() == pytest.approx(
        (knn.track_indptr.nbytes + knn.track_rows.nbytes + knn.row_sizes.nbytes) / 1e6)
    assert len(knn.track_rows) == X.nnz


# ----- runner registration -----

def test_runner_runs_exact_knn(tmp_path):
    from src.run_experiment import main
    from tests.test_run_experiment import _make_matrix, _write_processed
    processed = _write_processed(tmp_path, _make_matrix())
    out = tmp_path / "runs.csv"
    main(["--method", "exact_knn", "--size", "10k", "--k", "3", "--min-track-count", "0",
          "--processed-dir", str(processed), "--split-path", str(processed / "split.npz"),
          "--results-csv", str(out), "--n-neighbors", "4", "--weight-power", "2"])
    row = pd.read_csv(out).iloc[0]
    assert json.loads(row["params"]) == {"n_neighbors": 4, "weight_power": 2.0}
    assert not pd.isna(row["index_size_mb"])  # tiny fixture rounds to 0.000 MB


# ----- notebooks/minhash_sanity.py helpers -----

def test_neighbor_recall():
    assert ms.neighbor_recall(np.array([1, 2, 3]), np.array([2, 3, 9, 10])) == 0.5
    assert np.isnan(ms.neighbor_recall(np.array([1]), np.array([], dtype=int)))


def test_drop_row():
    rows, vals = ms.drop_row(np.array([4, 5, 6]), np.array([0.1, 1.0, 0.3]), 5)
    assert list(rows) == [4, 6] and list(vals) == [0.1, 0.3]


def test_bandings_to_run_adds_pick_once():
    assert ms.bandings_to_run(None) == ms.BANDINGS
    assert ms.bandings_to_run({"n_hashes": 128, "bands": 128, "rows": 1}) == ms.BANDINGS
    assert ms.bandings_to_run({"n_hashes": 64, "bands": 32, "rows": 2})[-1] == (64, 32, 2)


def test_done_and_knn_done_read_csv(tmp_path):
    p = tmp_path / "r.csv"
    assert ms.done_bandings(p, "10k") == set()
    pd.DataFrame({"size": ["10k", "100k"], "n_hashes": [128, 256], "bands": [64, 256],
                  "rows": [2, 1]}).to_csv(p, index=False)
    assert ms.done_bandings(p, "10k") == {(128, 64, 2)}
    k = tmp_path / "k.csv"
    pd.DataFrame({"size": ["10k"], "n_neighbors": [50], "weight_power": [2.0]}).to_csv(
        k, index=False)
    assert ms.knn_done(k, "10k") == {(50, 2.0)}
    assert ms.knn_done(k, "full") == set()


def test_pick_knn_rule():
    df = pd.DataFrame({"size": ["full"] * 3, "n_neighbors": [50, 200, 1000],
                       "weight_power": [1.0, 1.0, 2.0], "recall_mean": [0.50, 0.53, 0.534],
                       "mean_query_time_s": [0.01, 0.02, 0.05]})
    pick = ms.pick_knn(df, "full")
    assert pick["n_neighbors"] == 200  # within 0.005 of the best and faster
    assert ms.pick_knn(df, "10k") is None


def test_save_npz_key_keeps_other_keys(tmp_path):
    p = tmp_path / "j.npz"
    ms.save_npz_key(p, "jaccard_10k", [0.1, 0.2])
    ms.save_npz_key(p, "jaccard_100k", [0.3])
    ms.save_npz_key(p, "jaccard_10k", [0.5])
    d = np.load(p)
    assert sorted(d.files) == ["jaccard_100k", "jaccard_10k"]
    assert list(d["jaccard_10k"]) == [0.5]
