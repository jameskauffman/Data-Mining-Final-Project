"""Hold-out logic for the playlist recovery task (plan.md sections 2 and 4).

A split picks some test playlists and hides a fraction of each one's tracks.
Every method trains on the playlist matrix with those hidden tracks removed, then
tries to recover them from the visible part of each test playlist.

Typical use:

    split = make_split(X, n_test=1000)
    X_train = build_train(X, split)
    assert_no_leakage(X_train, split)
    X_train, kept = filter_rare_tracks(X_train)
    queries = build_queries(X_train, split)

Build the saved test and validation splits from the full matrix (plan.md T4b):

    python -m src.split
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

SEED = 2026
MIN_LEN = 10
HIDDEN_FRAC = 0.2
N_TEST = 1000
N_VAL = 1000
POOL_SIZE = 10_000
MIN_TRACK_COUNT = 5


@dataclass
class Split:
    """Which playlists are test playlists, and which of their tracks are hidden.

    test_rows: sorted int array of row indices into the playlist matrix.
    hidden: list with one entry per test row; hidden[i] is a sorted int array of
        the track (column) indices hidden from playlist test_rows[i].
    seed: the random seed that produced this split.
    """

    test_rows: np.ndarray
    hidden: list
    seed: int = SEED


def _check_playlist_matrix(X):
    """Raise if X is not a binary CSR matrix in canonical form (plan.md section 4)."""
    if not (sp.issparse(X) and X.format == "csr"):
        raise TypeError("expected a scipy CSR matrix")
    # Canonical means column indices sorted within each row and no duplicates.
    if not X.has_canonical_format:
        raise ValueError("CSR matrix must have sorted indices and no duplicate entries")
    if X.nnz and not np.all(X.data == 1):
        raise ValueError("playlist matrix must be binary (all stored values equal 1)")


def _row_tracks(X, row):
    """Return the track indices stored in one row of a CSR matrix."""
    return X.indices[X.indptr[row]:X.indptr[row + 1]]


def eligible_rows(X, min_len=MIN_LEN):
    """Return the indices of playlists with at least min_len tracks.

    Short playlists are not used for testing because hiding 20 percent of them
    leaves too little to query with (plan.md section 2).
    """
    lengths = np.diff(X.indptr)
    return np.flatnonzero(lengths >= min_len)


def choose_test_rows(X, n_test, rng, min_len=MIN_LEN, pool_rows=None, exclude_rows=None):
    """Pick n_test distinct test playlists uniformly at random.

    pool_rows: if given, only pick from these rows. Use the first 10k rows so the
        same test playlists exist in the 10k, 100k and full matrices.
    exclude_rows: rows that may not be picked, for example the test rows when
        drawing a separate validation split.
    Returns the chosen row indices, sorted.
    """
    candidates = eligible_rows(X, min_len)
    if pool_rows is not None:
        candidates = np.intersect1d(candidates, pool_rows)
    if exclude_rows is not None:
        candidates = np.setdiff1d(candidates, exclude_rows)
    if n_test > len(candidates):
        raise ValueError(
            f"asked for {n_test} test rows but only {len(candidates)} are eligible"
        )
    chosen = rng.choice(candidates, size=n_test, replace=False)
    return np.sort(chosen)


def hide_tracks(X, test_rows, rng, frac=HIDDEN_FRAC):
    """For each test playlist, choose floor(frac * length) tracks to hide, at least 1.

    Tracks are chosen uniformly at random within the playlist, not by position.
    Returns a list of sorted int arrays, one per test row.
    """
    hidden = []
    for row in test_rows:
        tracks = _row_tracks(X, row)
        n_hide = max(1, int(np.floor(frac * len(tracks))))
        if n_hide >= len(tracks):
            raise ValueError(f"row {row} would have no visible tracks left to query with")
        hidden.append(np.sort(rng.choice(tracks, size=n_hide, replace=False)))
    return hidden


def make_split(X, n_test, frac=HIDDEN_FRAC, min_len=MIN_LEN, pool_rows=None,
               exclude_rows=None, seed=SEED):
    """Build a full Split: choose test rows, then hide tracks in each.

    One random generator, seeded once, drives both steps, so the same inputs and
    seed always give exactly the same split.
    """
    _check_playlist_matrix(X)
    rng = np.random.default_rng(seed)
    test_rows = choose_test_rows(X, n_test, rng, min_len, pool_rows, exclude_rows)
    hidden = hide_tracks(X, test_rows, rng, frac)
    return Split(test_rows=test_rows, hidden=hidden, seed=seed)


def build_train(X, split):
    """Return a copy of X with every hidden (playlist, track) entry removed.

    This is the only matrix any method may see in fit(). Non-test rows are
    unchanged; test rows keep only their visible tracks. X itself is not modified.
    """
    _check_playlist_matrix(X)
    X_train = X.copy()
    for row, hid in zip(split.test_rows, split.hidden):
        start = X_train.indptr[row]
        is_hidden = np.isin(_row_tracks(X_train, row), hid)
        if is_hidden.sum() != len(hid):
            raise ValueError(f"row {row}: some hidden tracks are not in this matrix; "
                             "the split does not belong to this matrix")
        # Mark hidden entries as 0, then drop all stored zeros in one pass below.
        X_train.data[start + np.flatnonzero(is_hidden)] = 0
    X_train.eliminate_zeros()
    return X_train


def filter_rare_tracks(X_train, min_count=MIN_TRACK_COUNT):
    """Remove tracks that appear in fewer than min_count training playlists.

    Plan.md section 2: counts come from X_train, so hidden tracks never decide which
    tracks are kept. Removed tracks keep their column index (their column is just
    empty), so track indices and hidden sets still line up. Hidden sets are not
    changed: a hidden track that was removed cannot be recommended and counts as a
    miss. Use min_count=0 for the full-vocabulary ablation.
    Returns (filtered copy of X_train, boolean array marking the kept tracks).
    """
    # In a binary matrix, how often a column index appears = how many playlists have it.
    counts = np.bincount(X_train.indices, minlength=X_train.shape[1])
    keep = counts >= min_count
    X_filtered = X_train.copy()
    X_filtered.data[~keep[X_filtered.indices]] = 0
    X_filtered.eliminate_zeros()
    return X_filtered, keep


def build_queries(X_train, split):
    """Return the visible part of each test playlist, one row per test row, in order.

    Row i of the result is the query for split.test_rows[i] and split.hidden[i].
    """
    return X_train[split.test_rows]


def assert_no_leakage(X_train, split):
    """Raise AssertionError if any hidden track is still in its playlist's training row.

    A hidden track may still appear in other playlists; that is fine and is what
    lets methods recover it. Leakage means the exact (test playlist, hidden track)
    pair is visible during training.
    """
    for row, hid in zip(split.test_rows, split.hidden):
        leaked = np.intersect1d(_row_tracks(X_train, row), hid)
        if leaked.size:
            raise AssertionError(
                f"leakage: row {row} still contains hidden tracks {leaked[:10].tolist()}"
            )


def save_split(path, split):
    """Write a split to an .npz file.

    The hidden lists are stored as two flat arrays, the same way CSR stores rows:
    hidden_indices holds every hidden track back to back, and hidden_indptr[i] to
    hidden_indptr[i + 1] marks the slice for test row i. This avoids numpy object
    arrays, which need allow_pickle=True to load.
    """
    lengths = [len(h) for h in split.hidden]
    hidden_indptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    if split.hidden:
        hidden_indices = np.concatenate(split.hidden)
    else:
        hidden_indices = np.array([], dtype=np.int64)
    np.savez(
        path,
        test_rows=np.asarray(split.test_rows, dtype=np.int64),
        hidden_indptr=hidden_indptr,
        hidden_indices=hidden_indices,
        seed=np.int64(split.seed),
    )


def load_split(path):
    """Read a split written by save_split."""
    with np.load(path) as f:
        indptr = f["hidden_indptr"]
        indices = f["hidden_indices"]
        hidden = [indices[indptr[i]:indptr[i + 1]] for i in range(len(indptr) - 1)]
        return Split(test_rows=f["test_rows"], hidden=hidden, seed=int(f["seed"]))


def make_test_and_val_splits(X, n_test=N_TEST, n_val=N_VAL, pool_size=POOL_SIZE, seed=SEED):
    """Build the test split and a disjoint validation split (plan.md section 2).

    Both are drawn from the first pool_size rows, so they exist in every subset
    (10k, 100k, full). The test split is drawn first with seed, and does not depend
    on n_val. The validation split skips the test rows and uses seed + 1, so it is
    an independent draw. Use the validation split for tuning and the test split
    only for final results.
    """
    if pool_size > X.shape[0]:
        raise ValueError(f"pool_size {pool_size} is larger than the matrix ({X.shape[0]} rows)")
    pool = np.arange(pool_size)
    test = make_split(X, n_test, pool_rows=pool, seed=seed)
    val = make_split(X, n_val, pool_rows=pool, exclude_rows=test.test_rows, seed=seed + 1)
    return test, val


def main(argv=None):
    """Command line entry point: write split.npz and split_val.npz."""
    parser = argparse.ArgumentParser(description="Build the test and validation splits.")
    parser.add_argument("--matrix", default="data/processed/playlists.npz")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--n-test", type=int, default=N_TEST)
    parser.add_argument("--n-val", type=int, default=N_VAL)
    parser.add_argument("--pool-size", type=int, default=POOL_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    X = sp.load_npz(args.matrix).tocsr()
    test, val = make_test_and_val_splits(X, args.n_test, args.n_val, args.pool_size, args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_split(out_dir / "split.npz", test)
    save_split(out_dir / "split_val.npz", val)
    n_hidden = sum(len(h) for h in test.hidden)
    print(f"wrote {len(test.test_rows)} test rows ({n_hidden} hidden tracks) and "
          f"{len(val.test_rows)} validation rows to {out_dir}")


if __name__ == "__main__":
    main()
