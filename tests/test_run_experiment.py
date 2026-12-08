import csv
import json
import time

import numpy as np
import pytest
import scipy.sparse as sp

from src.run_experiment import (
    PreparedRun,
    append_result_row,
    main,
    check_split_fits,
    frac_short_lists,
    matrix_path_for_size,
    peak_rss_added_mb,
    prepare_run,
    run_once,
    score_recommendations,
)
from src.minhash_lsh import MinHashLSHFastRecommender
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


def test_append_result_row_rejects_missing_columns(tmp_path):
    out = tmp_path / "runs.csv"
    append_result_row(out, {"method": "popularity", "params": "{}", "recall_mean": 0.1})
    with pytest.raises(ValueError):
        append_result_row(out, {"method": "popularity", "recall_mean": 0.1})


def test_append_result_row_widens_header_for_new_columns(tmp_path):
    # Old results files (e.g. results/svd_tune.csv) predate index_size_mb, machine,
    # and extra. Appending a new-style row must keep the old rows and line them up.
    out = tmp_path / "runs.csv"
    append_result_row(out, {"method": "svd", "recall_mean": 0.4, "peak_mem_mb": 10})
    append_result_row(out, {"method": "svd", "recall_mean": 0.5, "index_size_mb": 2.0,
                            "peak_mem_mb": 20})
    with out.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header, rows = reader.fieldnames, list(reader)
    assert header == ["method", "recall_mean", "peak_mem_mb", "index_size_mb"]
    assert rows[0] == {"method": "svd", "recall_mean": "0.4", "peak_mem_mb": "10",
                       "index_size_mb": ""}
    assert rows[1] == {"method": "svd", "recall_mean": "0.5", "peak_mem_mb": "20",
                       "index_size_mb": "2.0"}
    assert not (tmp_path / "runs.csv.tmp").exists()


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
        time.sleep(0.05)  # hold array alive long enough for the Windows 15 ms sleep step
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


# ---------------------------------------------------------------------------
# M1 tests
# ---------------------------------------------------------------------------

def test_prepare_run_returns_correct_shape(tmp_path):
    X = _make_matrix()
    processed = _write_processed(tmp_path, X)
    prep = prepare_run("10k", processed / "split.npz", processed, min_track_count=0)
    assert isinstance(prep, PreparedRun)
    assert prep.n_rows == X.shape[0]
    assert prep.n_tracks == X.shape[1]
    assert prep.X_train is not None
    assert prep.queries is not None
    assert prep.split is not None
    assert prep.kept is not None


def test_score_recommendations_returns_metrics(tmp_path):
    X = _make_matrix()
    processed = _write_processed(tmp_path, X)
    prep = prepare_run("10k", processed / "split.npz", processed, min_track_count=0)
    # popularity recommender for deterministic output
    from src.baselines import make_recommender
    rec = make_recommender("popularity")
    rec.fit(prep.X_train)
    recs = rec.recommend(prep.queries, k=3)
    metrics = score_recommendations(recs, prep, k=3, seed=2026)
    assert "recall_mean" in metrics
    assert 0.0 <= metrics["recall_mean"] <= 1.0


def test_run_once_new_columns_present(tmp_path):
    processed = _write_processed(tmp_path, _make_matrix())
    row = run_once(
        method="popularity", size="10k", k=3,
        processed_dir=processed, split_path=processed / "split.npz",
        seed=2026, min_track_count=0,
    )
    assert "index_size_mb" in row
    assert "machine" in row
    assert "extra" in row
    machine = json.loads(row["machine"])
    assert "os" in machine and "cpu_count" in machine and "ram_gb" in machine
    # popularity has no index_size_mb method so it is empty
    assert row["index_size_mb"] == ""
    # popularity has no extra_stats so extra is empty JSON object
    assert json.loads(row["extra"]) == {}


def test_run_once_minhash_index_size_and_extra(tmp_path):
    processed = _write_processed(tmp_path, _make_matrix())
    row = run_once(
        method="minhash_lsh", size="10k", k=3,
        processed_dir=processed, split_path=processed / "split.npz",
        seed=2026, min_track_count=0,
        params={"n_hashes": 16, "bands": 16, "rows": 1, "max_candidates": 100},
    )
    assert float(row["index_size_mb"]) > 0
    extra = json.loads(row["extra"])
    assert "mean_candidates" in extra
    assert "median_candidates" in extra
    assert "frac_no_candidates" in extra


def test_run_once_gives_same_metrics_as_old_pipeline(tmp_path):
    # The pre-M1 run_once steps written out by hand (no prepare_run or
    # score_recommendations), so this fails if the refactor changed any result.
    from src.baselines import make_recommender
    from src.metrics import summarize
    from src.split import (assert_no_leakage, build_queries, build_train,
                           filter_rare_tracks, load_split)
    X = _make_matrix()
    processed = _write_processed(tmp_path, X)
    params = {"n_hashes": 16, "bands": 16, "rows": 1, "max_candidates": 10}
    for method, p in [("popularity", {}), ("minhash_lsh", params)]:
        row = run_once(method=method, size="10k", k=3, processed_dir=processed,
                       split_path=processed / "split.npz", seed=2026,
                       min_track_count=0, params=dict(p))
        split = load_split(processed / "split.npz")
        X_train = build_train(X, split)
        assert_no_leakage(X_train, split)
        X_train, _ = filter_rare_tracks(X_train, 0)
        queries = build_queries(X_train, split)
        if method == "popularity":
            rec = make_recommender("popularity", seed=2026)
        else:
            rec = MinHashLSHFastRecommender(seed=2026, **p)
        rec.fit(X_train)
        expected = summarize(rec.recommend(queries, k=3), split.hidden, seed=2026)
        for key, value in expected.items():
            assert row[key] == value, (method, key)


def test_save_recs_writes_npy(tmp_path):
    processed = _write_processed(tmp_path, _make_matrix())
    out = tmp_path / "recs" / "test.npy"
    run_once(
        method="popularity", size="10k", k=3,
        processed_dir=processed, split_path=processed / "split.npz",
        seed=2026, min_track_count=0, save_recs=str(out),
    )
    arr = np.load(out)
    assert arr.dtype == np.int32
    assert arr.ndim == 2 and arr.shape[1] == 3


def test_trace_malloc_adds_column(tmp_path):
    processed = _write_processed(tmp_path, _make_matrix())
    row = run_once(
        method="popularity", size="10k", k=3,
        processed_dir=processed, split_path=processed / "split.npz",
        seed=2026, min_track_count=0, trace_malloc=True,
    )
    assert "tracemalloc_peak_mb" in row
    assert float(row["tracemalloc_peak_mb"]) >= 0


def test_weight_power_not_1_added_to_params(tmp_path):
    processed = _write_processed(tmp_path, _make_matrix())
    results_csv = tmp_path / "runs.csv"
    main([
        "--method", "minhash_lsh", "--size", "10k", "--k", "3",
        "--n-hashes", "16", "--bands", "16", "--rows", "1",
        "--weight-power", "2.0", "--min-track-count", "0",
        "--processed-dir", str(processed),
        "--split-path", str(processed / "split.npz"),
        "--results-csv", str(results_csv),
    ])
    with results_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert json.loads(rows[0]["params"])["weight_power"] == 2.0


def test_weight_power_1_not_in_params(tmp_path):
    processed = _write_processed(tmp_path, _make_matrix())
    results_csv = tmp_path / "runs.csv"
    main([
        "--method", "minhash_lsh", "--size", "10k", "--k", "3",
        "--n-hashes", "16", "--bands", "16", "--rows", "1",
        "--weight-power", "1.0", "--min-track-count", "0",
        "--processed-dir", str(processed),
        "--split-path", str(processed / "split.npz"),
        "--results-csv", str(results_csv),
    ])
    with results_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert "weight_power" not in json.loads(rows[0]["params"])


def test_max_candidates_zero_passes_through(tmp_path):
    processed = _write_processed(tmp_path, _make_matrix())
    row = run_once(
        method="minhash_lsh", size="10k", k=3,
        processed_dir=processed, split_path=processed / "split.npz",
        seed=2026, min_track_count=0,
        params={"n_hashes": 16, "bands": 16, "rows": 1, "max_candidates": 0},
    )
    assert row["method"] == "minhash_lsh"
    # max_candidates=0 means no cap; run should complete without error
    assert 0.0 <= row["recall_mean"] <= 1.0


def test_frac_short_lists_counts_rows_with_padding():
    recs = np.array([[3, 1, 2], [4, -1, -1], [0, 5, -1], [7, 8, 9]])
    assert frac_short_lists(recs) == 0.5


def test_svd_knn_run_records_neighbors_and_short_lists(tmp_path):
    processed = _write_processed(tmp_path, _make_matrix())
    results_csv = tmp_path / "runs.csv"
    main(["--method", "svd_knn", "--size", "10k", "--k", "3", "--rank", "2",
          "--svd-method", "scipy", "--svd-weighting", "idf", "--svd-neighbors", "2",
          "--min-track-count", "0",
          "--processed-dir", str(processed), "--split-path", str(processed / "split.npz"),
          "--results-csv", str(results_csv)])
    with results_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["method"] == "svd_knn"
    assert json.loads(rows[0]["params"])["neighbors"] == 2
    assert 0 <= float(rows[0]["frac_short_lists"]) <= 1


def test_neighbors_flag_only_goes_with_svd_knn(tmp_path):
    """A row labeled svd is always plain SVD, and svd_knn always has its neighbors."""
    processed = _write_processed(tmp_path, _make_matrix())
    base = ["--size", "10k", "--k", "3", "--rank", "2", "--svd-method", "scipy",
            "--min-track-count", "0", "--processed-dir", str(processed),
            "--split-path", str(processed / "split.npz"),
            "--results-csv", str(tmp_path / "runs.csv")]
    with pytest.raises(SystemExit):
        main(["--method", "svd", "--svd-neighbors", "2", *base])
    with pytest.raises(SystemExit):
        main(["--method", "svd_knn", *base])


def test_every_method_writes_frac_short_lists(tmp_path):
    """One CSV can hold svd, svd_knn and other methods (the final benchmark does this)."""
    processed = _write_processed(tmp_path, _make_matrix())
    out = tmp_path / "mixed.csv"
    base = ["--size", "10k", "--k", "3", "--min-track-count", "0",
            "--processed-dir", str(processed), "--split-path", str(processed / "split.npz"),
            "--results-csv", str(out)]
    main(["--method", "svd_knn", "--rank", "2", "--svd-method", "scipy", "--svd-neighbors", "2", *base])
    main(["--method", "popularity", *base])
    main(["--method", "svd", "--rank", "2", "--svd-method", "scipy", *base])
    with out.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["method"] for r in rows] == ["svd_knn", "popularity", "svd"]
    assert all(r["frac_short_lists"] != "" for r in rows)
