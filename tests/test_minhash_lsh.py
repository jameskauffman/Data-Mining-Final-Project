import numpy as np
import pytest
import scipy.sparse as sp

from src.metrics import PAD, assert_valid_recommendations, per_playlist_metrics
from src.minhash_lsh import (
    EMPTY, PRIME, MinHashLSHFastRecommender, MinHashLSHRecommender, build_bucket_tables_fast,
    build_buckets, choose_bands, estimate_jaccard, exact_jaccard, find_candidates,
    find_candidates_fast, lsh_threshold, make_hash_params, minhash_signatures,
    minhash_signatures_fast, set_signature,
)
from src.split import build_queries, build_train, make_split


def csr_from_sets(sets, n_tracks):
    """Binary CSR matrix with one row per set of track indices."""
    rows = np.concatenate([np.full(len(s), i) for i, s in enumerate(sets)])
    cols = np.concatenate([np.asarray(s, dtype=np.int64) for s in sets])
    X = sp.csr_matrix((np.ones(len(cols), dtype=np.float32), (rows, cols)),
                      shape=(len(sets), n_tracks))
    X.sort_indices()
    return X


def controlled_pairs(n_pairs=1000, n_tracks=100_000, seed=2026):
    """Pairs of playlists whose true Jaccard is spread over 0 to 0.9.

    Each pair has a union of N tracks; s of them are shared and the rest are split
    between the two playlists, so the true Jaccard is s / N.
    """
    rng = np.random.default_rng(seed)
    sets = []
    for _ in range(n_pairs):
        n_union = rng.integers(20, 201)
        shared = rng.integers(0, int(0.9 * n_union) + 1)
        tracks = rng.choice(n_tracks, size=n_union, replace=False)
        only_a = rng.integers(0, n_union - shared + 1)
        a_part = tracks[:shared + only_a]
        b_part = np.concatenate([tracks[:shared], tracks[shared + only_a:]])
        if len(a_part) == 0 or len(b_part) == 0:  # keep both playlists non-empty
            a_part, b_part = tracks[:shared + 1], tracks[:shared + 1]
        sets += [np.sort(a_part), np.sort(b_part)]
    return csr_from_sets(sets, n_tracks)


def test_hash_params_are_seeded_and_in_range():
    a1, b1 = make_hash_params(128)
    a2, b2 = make_hash_params(128)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2)
    assert np.all((a1 >= 1) & (a1 < PRIME)) and np.all((b1 >= 0) & (b1 < PRIME))


def test_signature_matches_brute_force():
    a, b = make_hash_params(16)
    tracks = np.array([3, 17, 2_000_000, 42])
    expected = [min((int(ai) * int(x) + int(bi)) % PRIME for x in tracks)
                for ai, bi in zip(a, b)]
    assert set_signature(tracks, a, b).tolist() == expected


def test_signature_ignores_track_order_and_empty_sets():
    a, b = make_hash_params(32)
    assert np.array_equal(set_signature([5, 1, 9], a, b), set_signature([1, 5, 9], a, b))
    assert np.all(set_signature([], a, b) == EMPTY)


def test_estimated_jaccard_close_to_exact_on_1000_pairs():
    """T6 acceptance check (plan.md, revised 2026-11-01).

    With 128 hashes the estimate has standard deviation sqrt(J(1 - J) / 128), up to
    about 0.044, so a strict 0.05 bound on every pair would fail by chance. Instead:
    mean absolute error at most 0.05, and at least 95 percent of pairs within 3
    standard deviations of the true value.
    """
    X = controlled_pairs()
    a, b = make_hash_params(128)
    sigs = minhash_signatures(X, a, b)
    rows_a, rows_b = np.arange(0, X.shape[0], 2), np.arange(1, X.shape[0], 2)
    exact = exact_jaccard(X, rows_a, rows_b)
    est = estimate_jaccard(sigs[rows_a], sigs[rows_b])
    assert exact.min() <= 0.05 and exact.max() >= 0.85  # pairs cover the range
    err = np.abs(est - exact)
    assert err.mean() <= 0.05
    sd = np.sqrt(exact * (1 - exact) / 128)
    assert np.mean(err <= 3 * sd + 1e-12) >= 0.95


def test_disjoint_sets_estimate_zero_and_identical_sets_estimate_one():
    a, b = make_hash_params(128)
    s1, s2 = set_signature([1, 2, 3], a, b), set_signature([4, 5, 6], a, b)
    assert estimate_jaccard(s1, s2) == 0.0  # each h_i is one-to-one on tracks
    assert estimate_jaccard(s1, set_signature([3, 2, 1], a, b)) == 1.0


def test_choose_bands():
    assert choose_bands(128, 0.42) == (32, 4)
    for t in [0.1, 0.3, 0.5, 0.8]:
        bands, rows = choose_bands(128, t)
        assert bands * rows <= 128
        assert abs(lsh_threshold(bands, rows) - t) < 0.1


def test_buckets_find_similar_and_skip_disjoint():
    X = csr_from_sets([[0, 1, 2, 3], [0, 1, 2, 3], [50, 51, 52, 53]], n_tracks=100)
    a, b = make_hash_params(128)
    sigs = minhash_signatures(X, a, b)
    tables = build_buckets(sigs, bands=32, rows=4, indexed_rows=np.arange(3))
    cands = find_candidates(sigs[0], tables, rows=4)
    assert cands.tolist() == [0, 1]  # identical rows collide; the disjoint row never can


def test_hand_worked_recommendation():
    # Neighbors of {0, 1, 2}: row 0 (J = 0.75) adds track 3, row 1 (J = 0.5) adds 9.
    X = csr_from_sets([[0, 1, 2, 3], [0, 1, 2, 9, 10, 11], [50, 51, 52, 53]], n_tracks=100)
    model = MinHashLSHRecommender(n_hashes=128, bands=128, rows=1)
    model.fit(X)
    query = csr_from_sets([[0, 1, 2]], n_tracks=100)
    recs = model.recommend(query, k=10)
    assert recs[0, 0] == 3
    assert set(recs[0, 1:4].tolist()) == {9, 10, 11}  # all three come only from row 1
    assert np.all(recs[0, 4:] == PAD)  # row 2 shares nothing, so nothing else scores


def test_empty_rows_are_not_indexed():
    X = csr_from_sets([[0, 1, 2], [5]], n_tracks=10)
    X = sp.vstack([X, sp.csr_matrix((1, 10), dtype=np.float32)]).tocsr()
    model = MinHashLSHRecommender(n_hashes=16, bands=16, rows=1)
    model.fit(X)
    empty_query = sp.csr_matrix((1, 10), dtype=np.float32)
    assert np.all(model.recommend(empty_query, k=5) == PAD)


def test_max_candidates_keeps_best_neighbors():
    X = csr_from_sets([[0, 1, 2, 3], [0, 1, 7, 8], [0, 20, 21, 22]], n_tracks=100)
    model = MinHashLSHRecommender(n_hashes=128, bands=128, rows=1, max_candidates=1)
    model.fit(X)
    nbrs, _ = model.neighbors(np.array([0, 1, 2]))
    assert nbrs.tolist() == [0]


def clustered_playlists(n_clusters=20, per_cluster=50, pool=40, length=20, seed=2026):
    """Playlists that each draw tracks from their cluster's own pool of tracks."""
    rng = np.random.default_rng(seed)
    sets = [rng.choice(np.arange(c * pool, (c + 1) * pool), size=length, replace=False)
            for c in range(n_clusters) for _ in range(per_cluster)]
    return csr_from_sets(sets, n_tracks=n_clusters * pool)


def test_recommend_contract_and_beats_random():
    X = clustered_playlists()
    split = make_split(X, n_test=100)
    X_train = build_train(X, split)
    queries = build_queries(X_train, split)
    model = MinHashLSHRecommender(bands=64, rows=2)
    model.fit(X_train)
    k = 50
    recs = model.recommend(queries, k=k)
    assert_valid_recommendations(recs, queries, k=k)
    recall = per_playlist_metrics(recs, split.hidden)["recall"].mean()
    random_recall = k / X.shape[1]  # expected recall of uniform random picks
    assert recall > 5 * random_recall
    assert np.array_equal(recs, model.recommend(queries, k=k))  # deterministic


def test_bands_times_rows_too_large_raises():
    with pytest.raises(ValueError):
        MinHashLSHRecommender(n_hashes=128, bands=33, rows=4)


def test_fast_reference_outputs_match_on_1k_sample():
    X = clustered_playlists(n_clusters=20, per_cluster=50)
    split = make_split(X, n_test=100)
    X_train = build_train(X, split)
    queries = build_queries(X_train, split)

    n_hashes = 128
    bands = 32
    rows = 4

    ref = MinHashLSHRecommender(n_hashes=n_hashes, bands=bands, rows=rows, seed=2026)
    fast = MinHashLSHFastRecommender(n_hashes=n_hashes, bands=bands, rows=rows, seed=2026)
    ref.fit(X_train)
    fast.fit(X_train)

    assert np.array_equal(ref.signatures, fast.signatures)

    nonempty = np.flatnonzero(np.diff(X_train.indptr) > 0)
    ref_tables = build_buckets(ref.signatures, bands, rows, nonempty)
    fast_tables = build_bucket_tables_fast(ref.signatures, bands, rows, nonempty)
    for q in queries[:20]:
        query_tracks = q.indices
        query_sig = set_signature(query_tracks, ref.a, ref.b)
        c_ref = find_candidates(query_sig, ref_tables, rows)
        c_fast = find_candidates_fast(query_sig, fast_tables, rows)
        assert np.array_equal(c_ref, c_fast)

    recs_ref = ref.recommend(queries, k=50)
    recs_fast = fast.recommend(queries, k=50)
    assert np.array_equal(recs_ref, recs_fast)


def test_fast_signatures_handle_empty_rows_and_block_edges():
    X = csr_from_sets([[1, 2], [3], [4, 5, 6], [7]], n_tracks=10)
    empty = sp.csr_matrix((1, 10), dtype=np.float32)
    # Empty rows at the start, middle, and end, with blocks that split them up.
    X = sp.vstack([empty, X[:2], empty, empty, X[2:], empty]).tocsr()
    a, b = make_hash_params(32)
    for block in (1, 2, 3, 256):
        assert np.array_equal(minhash_signatures_fast(X, a, b, block=block),
                              minhash_signatures(X, a, b))


def test_fast_tables_match_dict_tables_with_no_rows_indexed():
    a, b = make_hash_params(16)
    sigs = minhash_signatures(csr_from_sets([[1, 2]], n_tracks=5), a, b)
    tables = build_bucket_tables_fast(sigs, bands=4, rows=4, indexed_rows=[])
    assert find_candidates_fast(sigs[0], tables, rows=4).size == 0


def test_fast_recommender_reuses_reference_scoring():
    # T7 must only replace the build steps; scoring is inherited, not copied.
    assert MinHashLSHFastRecommender.recommend is MinHashLSHRecommender.recommend
    assert MinHashLSHFastRecommender.neighbors is MinHashLSHRecommender.neighbors


# ---------------------------------------------------------------------------
# M2 tests
# ---------------------------------------------------------------------------

def test_weight_power_1_gives_same_recs():
    X = clustered_playlists()
    split = make_split(X, n_test=100)
    X_train = build_train(X, split)
    queries = build_queries(X_train, split)
    base = MinHashLSHFastRecommender(n_hashes=64, bands=32, rows=2, seed=2026)
    powered = MinHashLSHFastRecommender(n_hashes=64, bands=32, rows=2, seed=2026,
                                        weight_power=1.0)
    base.fit(X_train)
    powered.fit(X_train)
    assert np.array_equal(base.recommend(queries, k=50), powered.recommend(queries, k=50))


def test_weight_power_2_changes_recs():
    # Squaring the votes favors close neighbors, so the ranking must change somewhere.
    X = clustered_playlists()
    split = make_split(X, n_test=100)
    X_train = build_train(X, split)
    queries = build_queries(X_train, split)
    base = MinHashLSHFastRecommender(n_hashes=64, bands=32, rows=2, seed=2026)
    powered = MinHashLSHFastRecommender(n_hashes=64, bands=32, rows=2, seed=2026,
                                        weight_power=2.0)
    base.fit(X_train)
    powered.fit(X_train)
    recs_base = base.recommend(queries, k=50)
    recs_powered = powered.recommend(queries, k=50)
    assert_valid_recommendations(recs_powered, queries, k=50)
    assert not np.array_equal(recs_base, recs_powered)


def test_weight_power_scores_are_powered_votes():
    # Fix the neighbors and their estimates so only the voting is tested.
    # Track 10 gets one vote of 0.6; track 11 gets two votes of 0.4.
    # p=1: 0.6 < 0.8, so 11 ranks first.  p=2: 0.36 > 0.32, so 10 ranks first.
    X_train = csr_from_sets([[10], [11], [11]], n_tracks=20)
    queries = csr_from_sets([[0]], n_tracks=20)
    firsts = {}
    for p in (1.0, 2.0):
        model = MinHashLSHRecommender(n_hashes=16, bands=16, rows=1, weight_power=p)
        model.fit(X_train)

        def fixed_neighbors(query_tracks, model=model):
            model._raw_candidate_count = 3
            return np.array([0, 1, 2]), np.array([0.6, 0.4, 0.4])

        model.neighbors = fixed_neighbors
        firsts[p] = model.recommend(queries, k=2)[0].tolist()
    assert firsts[1.0] == [11, 10]
    assert firsts[2.0] == [10, 11]


def _capped_vs_uncapped(cap):
    X = clustered_playlists()
    split = make_split(X, n_test=50)
    X_train = build_train(X, split)
    queries = build_queries(X_train, split)
    q = queries.indices[queries.indptr[0]:queries.indptr[1]]
    uncapped = MinHashLSHFastRecommender(n_hashes=128, bands=128, rows=1, seed=2026,
                                         max_candidates=cap)
    small = MinHashLSHFastRecommender(n_hashes=128, bands=128, rows=1, seed=2026,
                                      max_candidates=5)
    uncapped.fit(X_train)
    small.fit(X_train)
    n_all, _ = uncapped.neighbors(q)
    n_small, _ = small.neighbors(q)
    return n_all, n_small, uncapped._raw_candidate_count


def test_max_candidates_none_keeps_all():
    n_all, n_small, raw = _capped_vs_uncapped(None)
    assert len(n_small) == 5 < len(n_all) == raw


def test_max_candidates_zero_keeps_all():
    n_all, n_small, raw = _capped_vs_uncapped(0)
    assert len(n_small) == 5 < len(n_all) == raw


def test_set_banding_matches_fresh_fit():
    X = clustered_playlists()
    split = make_split(X, n_test=100)
    X_train = build_train(X, split)
    queries = build_queries(X_train, split)

    # Fresh fit at 64x2.
    fresh = MinHashLSHFastRecommender(n_hashes=128, bands=64, rows=2, seed=2026)
    fresh.fit(X_train)
    recs_fresh = fresh.recommend(queries, k=50)

    # Fit at 128x1 then rebanding to 64x2 must give the same recs.
    rebanded = MinHashLSHFastRecommender(n_hashes=128, bands=128, rows=1, seed=2026)
    rebanded.fit(X_train)
    rebanded.set_banding(64, 2)
    recs_rebanded = rebanded.recommend(queries, k=50)

    assert np.array_equal(recs_fresh, recs_rebanded)


def test_set_banding_raises_if_bands_rows_too_large():
    X = csr_from_sets([[0, 1, 2]], n_tracks=10)
    model = MinHashLSHFastRecommender(n_hashes=16, bands=16, rows=1, seed=2026)
    model.fit(X)
    with pytest.raises(ValueError):
        model.set_banding(10, 2)  # 10 * 2 = 20 > 16


def test_extra_stats_filled_after_recommend():
    X = clustered_playlists()
    split = make_split(X, n_test=50)
    X_train = build_train(X, split)
    queries = build_queries(X_train, split)
    model = MinHashLSHFastRecommender(n_hashes=64, bands=32, rows=2, seed=2026)
    model.fit(X_train)
    model.recommend(queries, k=50)
    stats = model.extra_stats
    assert "mean_candidates" in stats
    assert "median_candidates" in stats
    assert "frac_no_candidates" in stats
    assert 0.0 <= stats["frac_no_candidates"] <= 1.0
    assert stats["mean_candidates"] >= 0.0
    assert stats["median_candidates"] >= 0.0


def test_extra_stats_counts_before_cap():
    # Query 0 overlaps both training rows; query 1 overlaps neither.
    X_train = csr_from_sets([[0, 1, 2, 3], [0, 1, 2, 4], [5, 6, 7]], n_tracks=30)
    queries = csr_from_sets([[0, 1, 2], [20, 21, 22]], n_tracks=30)
    model = MinHashLSHFastRecommender(n_hashes=64, bands=64, rows=1, seed=2026,
                                      max_candidates=1)
    model.fit(X_train)
    model.recommend(queries, k=5)
    # Rows 0 and 1 share tracks with query 0 (Jaccard 0.75), so with 64 one-row bands
    # both are bucket-mates; the cap of 1 must not shrink the reported count.
    assert model.extra_stats == {"frac_no_candidates": 0.5,
                                 "mean_candidates": 1.0, "median_candidates": 1.0}


def test_indexed_rows_stored_at_fit():
    X = csr_from_sets([[0, 1], [2, 3], []], n_tracks=10)
    model = MinHashLSHFastRecommender(n_hashes=16, bands=16, rows=1, seed=2026)
    model.fit(X)
    # Row 2 is empty; only rows 0 and 1 should be indexed.
    assert set(model.indexed_rows.tolist()) == {0, 1}
