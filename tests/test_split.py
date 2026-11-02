import numpy as np
import pytest
import scipy.sparse as sp

from src.split import (
    Split, assert_no_leakage, build_queries, build_train, choose_test_rows,
    eligible_rows, filter_rare_tracks, hide_tracks, load_split, main, make_split,
    make_test_and_val_splits, save_split,
)


def row_tracks(M, row):
    return M.indices[M.indptr[row]:M.indptr[row + 1]]


def test_eligible_rows_respects_min_len(X):
    lengths = np.diff(X.indptr)
    rows = eligible_rows(X, min_len=10)
    assert np.all(lengths[rows] >= 10)
    assert len(rows) == np.sum(lengths >= 10)


def test_test_rows_are_eligible_sorted_and_unique(X):
    split = make_split(X, n_test=50)
    assert np.all(np.diff(X.indptr)[split.test_rows] >= 10)
    assert np.all(np.diff(split.test_rows) > 0)


def test_pool_and_exclude_rows(X):
    rng = np.random.default_rng(2026)
    pool = np.arange(100)
    first = choose_test_rows(X, 10, rng, pool_rows=pool)
    assert np.all(first < 100)
    second = choose_test_rows(X, 10, rng, pool_rows=pool, exclude_rows=first)
    assert np.intersect1d(first, second).size == 0


def test_too_many_test_rows_raises(X):
    with pytest.raises(ValueError):
        make_split(X, n_test=X.shape[0] + 1)


def test_split_is_deterministic(X):
    a = make_split(X, n_test=50)
    b = make_split(X, n_test=50)
    c = make_split(X, n_test=50, seed=7)
    assert np.array_equal(a.test_rows, b.test_rows)
    assert all(np.array_equal(h1, h2) for h1, h2 in zip(a.hidden, b.hidden))
    assert not np.array_equal(a.test_rows, c.test_rows)


def test_hidden_sizes_and_contents(X):
    split = make_split(X, n_test=50)
    for row, hid in zip(split.test_rows, split.hidden):
        tracks = row_tracks(X, row)
        assert len(hid) == max(1, int(np.floor(0.2 * len(tracks))))
        assert np.all(np.diff(hid) > 0)  # sorted and no repeats
        assert np.all(np.isin(hid, tracks))  # hidden tracks come from the playlist


def test_at_least_one_track_hidden():
    # 10 tracks with frac 0.05 gives floor(0.5) = 0, which must round up to 1.
    X = sp.csr_matrix(np.ones((1, 10), dtype=np.float32))
    hidden = hide_tracks(X, np.array([0]), np.random.default_rng(2026), frac=0.05)
    assert len(hidden[0]) == 1


def test_build_train_removes_exactly_the_hidden_tracks(X):
    split = make_split(X, n_test=50)
    X_train = build_train(X, split)
    assert X_train.shape == X.shape
    assert X_train.nnz == X.nnz - sum(len(h) for h in split.hidden)
    test_set = set(split.test_rows.tolist())
    for row in range(X.shape[0]):
        if row in test_set:
            continue
        assert np.array_equal(row_tracks(X_train, row), row_tracks(X, row))
    for row, hid in zip(split.test_rows, split.hidden):
        expected = np.setdiff1d(row_tracks(X, row), hid)
        assert np.array_equal(row_tracks(X_train, row), expected)


def test_build_train_does_not_modify_input(X):
    before = X.copy()
    build_train(X, make_split(X, n_test=50))
    assert (X != before).nnz == 0


def test_hidden_tracks_absent_from_training(X):
    """The leakage test (plan.md section 4): no hidden track reaches training data."""
    split = make_split(X, n_test=50)
    X_train = build_train(X, split)
    assert_no_leakage(X_train, split)
    # Check it a second, independent way: look up each hidden cell directly.
    for row, hid in zip(split.test_rows, split.hidden):
        assert X_train[row, hid].sum() == 0


def test_leakage_check_catches_a_leak(X):
    split = make_split(X, n_test=50)
    with pytest.raises(AssertionError):
        assert_no_leakage(X, split)  # the original matrix still has hidden tracks
    # A single leaked cell must also be caught.
    X_train = build_train(X, split).tolil()
    X_train[split.test_rows[0], split.hidden[0][0]] = 1
    with pytest.raises(AssertionError):
        assert_no_leakage(X_train.tocsr(), split)


def test_queries_are_the_visible_part(X):
    split = make_split(X, n_test=50)
    X_train = build_train(X, split)
    queries = build_queries(X_train, split)
    assert queries.shape == (50, X.shape[1])
    for i, (row, hid) in enumerate(zip(split.test_rows, split.hidden)):
        q = row_tracks(queries, i)
        assert np.array_equal(q, row_tracks(X_train, row))
        assert np.intersect1d(q, hid).size == 0


def test_split_from_other_matrix_is_rejected(X):
    # Claim a track is hidden from row 0 when row 0 never contained it.
    missing = np.setdiff1d(np.arange(X.shape[1]), row_tracks(X, 0))[:1]
    split = Split(test_rows=np.array([0]), hidden=[missing])
    with pytest.raises(ValueError):
        build_train(X, split)


def test_rejects_bad_matrices(X):
    with pytest.raises(TypeError):
        make_split(X.toarray(), n_test=5)
    with pytest.raises(ValueError):
        make_split(X * 2, n_test=5)


def test_save_load_roundtrip(X, tmp_path):
    split = make_split(X, n_test=50)
    path = tmp_path / "split.npz"
    save_split(path, split)
    loaded = load_split(path)
    assert np.array_equal(loaded.test_rows, split.test_rows)
    assert len(loaded.hidden) == len(split.hidden)
    assert all(np.array_equal(a, b) for a, b in zip(loaded.hidden, split.hidden))
    assert loaded.seed == 2026


def test_save_load_empty_split(tmp_path):
    path = tmp_path / "empty.npz"
    save_split(path, Split(test_rows=np.array([], dtype=np.int64), hidden=[]))
    loaded = load_split(path)
    assert len(loaded.test_rows) == 0 and loaded.hidden == []


def test_test_and_val_splits_are_disjoint_and_in_pool(X):
    test, val = make_test_and_val_splits(X, n_test=20, n_val=20, pool_size=100)
    assert np.intersect1d(test.test_rows, val.test_rows).size == 0
    assert np.all(test.test_rows < 100) and np.all(val.test_rows < 100)
    assert test.seed == 2026 and val.seed == 2027


def test_test_split_does_not_depend_on_n_val(X):
    a, _ = make_test_and_val_splits(X, n_test=20, n_val=10, pool_size=100)
    b, _ = make_test_and_val_splits(X, n_test=20, n_val=30, pool_size=100)
    assert np.array_equal(a.test_rows, b.test_rows)
    assert all(np.array_equal(h1, h2) for h1, h2 in zip(a.hidden, b.hidden))


def test_split_works_on_prefix_subset(X):
    # Splits drawn from the full matrix must also fit the smaller prefix subsets.
    test, _ = make_test_and_val_splits(X, n_test=20, n_val=20, pool_size=100)
    X_small = X[:150]
    assert_no_leakage(build_train(X_small, test), test)


def test_pool_size_too_large_raises(X):
    with pytest.raises(ValueError):
        make_test_and_val_splits(X, pool_size=X.shape[0] + 1)


def test_cli_rerun_gives_identical_splits(X, tmp_path):
    matrix = tmp_path / "playlists.npz"
    sp.save_npz(matrix, X)
    args = ["--matrix", str(matrix), "--n-test", "20", "--n-val", "20", "--pool-size", "100"]
    main(args + ["--out-dir", str(tmp_path / "run1")])
    main(args + ["--out-dir", str(tmp_path / "run2")])
    for name in ["split.npz", "split_val.npz"]:
        a = load_split(tmp_path / "run1" / name)
        b = load_split(tmp_path / "run2" / name)
        assert np.array_equal(a.test_rows, b.test_rows)
        assert all(np.array_equal(h1, h2) for h1, h2 in zip(a.hidden, b.hidden))


def test_filter_rare_tracks_counts_training_rows_only():
    # Track 0 is in 3 playlists, track 1 in 2, track 2 in 1.
    X = sp.csr_matrix(np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0]], dtype=np.float32))
    X_filtered, keep = filter_rare_tracks(X, min_count=2)
    assert keep.tolist() == [True, True, False]
    assert X_filtered.shape == X.shape  # columns are emptied, never renumbered
    assert X_filtered[:, 2].nnz == 0
    assert np.array_equal(X_filtered[:, :2].toarray(), X[:, :2].toarray())
    assert X.nnz == 6  # the input is not modified


def test_filter_ignores_hidden_occurrences(X):
    # A track's count must not include the playlists it was hidden from.
    split = make_split(X, n_test=50)
    X_train = build_train(X, split)
    _, keep = filter_rare_tracks(X_train, min_count=3)
    train_counts = np.bincount(X_train.indices, minlength=X.shape[1])
    assert np.array_equal(keep, train_counts >= 3)
    assert_no_leakage(filter_rare_tracks(X_train, 3)[0], split)


def test_filter_min_count_zero_keeps_everything(X):
    X_filtered, keep = filter_rare_tracks(X, min_count=0)
    assert keep.all() and (X_filtered != X).nnz == 0
