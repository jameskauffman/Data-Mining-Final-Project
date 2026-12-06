import csv
import json

import numpy as np
import pytest
import scipy.sparse as sp

from src.run_experiment import (
    append_result_row,
    main,
    check_split_fits,
    matrix_path_for_size,
    peak_rss_added_mb,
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


def test_check_split_fits():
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
    check_split_fits(split, n_rows=9)  # every row fits: no error
    with pytest.raises(ValueError):  # row 8 is outside: never trim silently
        check_split_fits(split, n_rows=6)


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
        min_track_count=0,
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
            "--min-track-count",
            "0",
        ]
    )

    with results_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["method"] == "random"


def _write_processed(tmp_path, X):
    processed = tmp_path / "processed"
    processed.mkdir()
    for name in ["playlists.npz", "playlists_10k.npz", "playlists_100k.npz"]:
        sp.save_npz(processed / name, X)
    save_split(processed / "split.npz", make_split(X, n_test=2, min_len=2, seed=2026))
    return processed


def test_append_result_row_rejects_different_columns(tmp_path):
    out = tmp_path / "runs.csv"
    append_result_row(out, {"method": "popularity", "recall_mean": 0.1})
    with pytest.raises(ValueError):
        append_result_row(out, {"method": "popularity", "params": "{}", "recall_mean": 0.1})


def test_minhash_run_records_params_and_filter(tmp_path):
    processed = _write_processed(tmp_path, _make_matrix())
    row = run_once(
        method="minhash_lsh", size="10k", k=3, processed_dir=processed,
        split_path=processed / "split.npz", min_track_count=0,
        params={"n_hashes": 16, "bands": 16, "rows": 1, "max_candidates": 10},
    )
    assert json.loads(row["params"])["bands"] == 16
    assert row["min_track_count"] == 0
    assert row["n_tracks_kept"] == 5


def test_rare_track_filter_applies_to_training_and_queries(tmp_path):
    # Every track is in at most 3 of the 6 playlists, so min_track_count=5 removes
    # them all: queries come out empty and nothing can be recovered.
    processed = _write_processed(tmp_path, _make_matrix())
    row = run_once(
        method="minhash_lsh", size="10k", k=3, processed_dir=processed,
        split_path=processed / "split.npz", min_track_count=5,
    )
    assert row["n_tracks_kept"] == 0
    assert row["n_empty_queries"] == 2
    assert row["recall_mean"] == 0.0


def test_peak_rss_added_mb_sees_a_big_allocation():
    def allocate():
        a = np.ones(50 * 2**20 // 8)  # 50 MB, touched so it is really resident
        return a.sum()

    total, mb = peak_rss_added_mb(allocate)
    assert total == 50 * 2**20 // 8
    assert 35 < mb < 200


def test_svd_idf_run_records_params_and_memory(tmp_path):
    processed = _write_processed(tmp_path, _make_matrix())
    results_csv = tmp_path / "runs.csv"
    main(["--method", "svd", "--size", "10k", "--k", "3", "--rank", "2",
          "--svd-method", "scipy", "--svd-weighting", "idf", "--svd-rescale",
          "--measure-memory", "--min-track-count", "0",
          "--processed-dir", str(processed), "--split-path", str(processed / "split.npz"),
          "--results-csv", str(results_csv)])
    with results_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert json.loads(rows[0]["params"]) == {"method": "scipy", "rank": 2,
                                             "weighting": "idf", "rescale": True}
    assert float(rows[0]["peak_mem_mb"]) >= 0
