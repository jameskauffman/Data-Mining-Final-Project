"""Shared test fixtures. Tests use small synthetic matrices, never the real data."""

import numpy as np
import pytest
import scipy.sparse as sp


def make_playlists(n_rows=300, n_tracks=400, min_len=3, max_len=60, seed=2026):
    """Random binary CSR playlist matrix with lengths in [min_len, max_len)."""
    rng = np.random.default_rng(seed)
    rows, cols = [], []
    for r in range(n_rows):
        length = rng.integers(min_len, max_len)
        rows.append(np.full(length, r))
        cols.append(rng.choice(n_tracks, size=length, replace=False))
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.ones(len(rows), dtype=np.float32)
    X = sp.csr_matrix((data, (rows, cols)), shape=(n_rows, n_tracks))
    X.sort_indices()
    return X


@pytest.fixture
def X():
    return make_playlists()
