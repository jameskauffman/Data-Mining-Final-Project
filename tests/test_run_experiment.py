import csv

import numpy as np
import pytest
import scipy.sparse as sp

from src.run_experiment import (
    append_result_row,
    main,
    matrix_path_for_size,
    restrict_split_to_rows,
    run_once,
)
from src.split import Split, make_split, save_split


def _make_matrix():
    rows = [
        [1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 0, 1, 1],
        [1, 0, 0, 1, 0],
        [0, 0, 1, 0, 1],
    ]
    X = sp.csr_matrix(np.array(rows, dtype=np.float32))
    X.sort_indices()
    return X


def test_matrix_path_for_size(tmp_path):
    assert matrix_path_for_size(tmp_path, "10k").name == "playlists_10k.npz"
    assert matrix_path_for_size(tmp_path, "100k").name == "playlists_100k.npz"
    assert matrix_path_for_size(tmp_path, "full").name == "playlists.npz"
    with pytest.raises(ValueError):
        matrix_path_for_size(tmp_path, "tiny")


def test_restrict_split_to_rows():
    split = Split(
        test_rows=np.array([0, 2, 5, 8], dtype=np.int64),
        hidden=[
            np.array([1]),
            np.array([2]),
            np.array([3]),
            np.array([4]),
        ],
        seed=2026,
    )
    reduced = restrict_split_to_rows(split, n_rows=6)
    assert reduced.test_rows.tolist() == [0, 2, 5]
    assert [h.tolist() for h in reduced.hidden] == [[1], [2], [3]]
    with pytest.raises(ValueError):
        restrict_split_to_rows(split, n_rows=0)


def test_append_result_row_creates_csv(tmp_path):
    out = tmp_path / "results" / "runs.csv"
    row = {"method": "popularity", "size": "10k", "recall_mean": 0.1}
    append_result_row(out, row)
    append_result_row(out, row)

    with out.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["method"] == "popularity"


def test_run_once_runs_end_to_end(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()

    X = _make_matrix()
    sp.save_npz(processed / "playlists.npz", X)
    sp.save_npz(processed / "playlists_10k.npz", X)
    sp.save_npz(processed / "playlists_100k.npz", X)

    split = make_split(X, n_test=2, min_len=2, seed=2026)
    save_split(processed / "split.npz", split)

    row = run_once(
        method="popularity",
        size="10k",
        k=3,
        processed_dir=processed,
        split_path=processed / "split.npz",
        seed=2026,
    )
    assert row["method"] == "popularity"
    assert row["size"] == "10k"
    assert row["k"] == 3
    assert row["n_test"] == 2
    assert 0.0 <= row["recall_mean"] <= 1.0


def test_main_appends_a_result_row(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    results_csv = tmp_path / "results" / "runs.csv"

    X = _make_matrix()
    sp.save_npz(processed / "playlists.npz", X)
    sp.save_npz(processed / "playlists_10k.npz", X)
    sp.save_npz(processed / "playlists_100k.npz", X)
    split = make_split(X, n_test=2, min_len=2, seed=2026)
    save_split(processed / "split.npz", split)

    main(
        [
            "--method",
            "random",
            "--size",
            "10k",
            "--k",
            "3",
            "--processed-dir",
            str(processed),
            "--split-path",
            str(processed / "split.npz"),
            "--results-csv",
            str(results_csv),
        ]
    )

    with results_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["method"] == "random"
