"""Tests for notebooks/minhash_report_plots.py (no real data needed)."""

import numpy as np
import pandas as pd
import pytest

from notebooks import final_benchmark as fb
from notebooks import minhash_report_plots as rp


def test_bin_index_half_open_bins():
    edges = [0, 10, 20, np.inf]
    assert list(rp.bin_index([0, 9, 10, 19, 20, 500], edges)) == [0, 0, 1, 1, 2, 2]


def test_popularity_bin_zero_means_filtered():
    # A count of 0 in the filtered training matrix is the "<5 (filtered)" bin.
    assert list(rp.bin_index([0, 5, 19, 20, 1000], rp.POP_EDGES)) == [0, 1, 1, 2, 4]


def test_recall_by_bin_means_counts_and_empty_bins():
    recall = np.array([0.0, 1.0, 0.5, 0.5])
    bins = np.array([0, 0, 2, 2])
    stats, counts = rp.recall_by_bin(recall, bins, 3)
    assert list(counts) == [2, 0, 2]
    assert stats[0, 0] == pytest.approx(0.5)
    assert stats[2, 0] == pytest.approx(0.5)
    assert np.isnan(stats[1]).all()
    assert stats[0, 1] <= stats[0, 0] <= stats[0, 2]


def test_hidden_hits_ignores_padding():
    recs = np.array([[5, 3, -1], [7, -1, -1]])
    hidden = [np.array([3, 9]), np.array([1, 7])]
    hits, tracks = rp.hidden_hits(recs, hidden)
    assert list(hits) == [True, False, False, True]
    assert list(tracks) == [3, 9, 1, 7]


def test_hidden_hits_never_counts_pad_as_hit():
    hits, _ = rp.hidden_hits(np.array([[-1, -1]]), [np.array([4])])
    assert list(hits) == [False]


def test_find_recs_prefers_final_then_falls_back(tmp_path):
    (tmp_path / "final_svd_10k.npy").write_bytes(b"x")
    (tmp_path / "minhash_10k.npy").write_bytes(b"x")
    found = rp.find_recs("10k", tmp_path)
    assert found == {"minhash_lsh": tmp_path / "minhash_10k.npy",
                     "svd": tmp_path / "final_svd_10k.npy"}
    (tmp_path / "final_minhash_lsh_10k.npy").write_bytes(b"x")
    assert rp.find_recs("10k", tmp_path)["minhash_lsh"] == tmp_path / "final_minhash_lsh_10k.npy"
    assert rp.find_recs("100k", tmp_path) == {}


def test_median_by_size_orders_and_skips_missing():
    df = pd.DataFrame({"size": ["100k", "10k", "10k", "10k"],
                       "fit_time_s": [5.0, 1.0, 3.0, 2.0]})
    m = rp.median_by_size(df, "fit_time_s")
    assert list(m["n"]) == [10_000, 100_000]
    assert list(m["median"]) == [2.0, 5.0]
    assert list(m["min"]) == [1.0, 5.0] and list(m["max"]) == [3.0, 5.0]


def _scale_df(size_list):
    rows = []
    for size in size_list:
        for rep in range(2):
            rows.append({"size": size, "recall_mean": 0.4, "recall_ci_low": 0.38,
                         "recall_ci_high": 0.42, "fit_time_s": 1.0 + rep,
                         "mean_query_time_s": 0.003, "peak_mem_mb": 50.0 + rep,
                         "index_size_mb": 12.0})
    return pd.DataFrame(rows)


def _tune_df():
    rows = []
    for size in ["10k", "100k"]:
        for nh in (64, 128):
            for r in (1, 2):
                for mc in (250, 0):
                    rows.append({"size": size, "n_hashes": nh, "bands": nh // r, "rows": r,
                                 "max_candidates": mc, "weight_power": 1.0,
                                 "recall_mean": 0.3 + 0.01 * r + nh / 1e4,
                                 "mean_query_time_s": 0.001 * nh / r})
    return pd.DataFrame(rows)


def test_figures_are_written(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(rp, "FIGURES", tmp_path)
    trace = pd.DataFrame({"size": ["10k"], "tracemalloc_peak_mb": [40.0]})
    rp.plot_scale(plt, _scale_df(["10k", "100k"]), _scale_df(["10k"]), trace)
    picked = {"n_hashes": 128, "rows": 1, "max_candidates": 250, "weight_power": 1.0,
              "size_picked_on": "full"}
    rp.plot_tradeoff(plt, _tune_df(), picked)

    data = {"query_len": np.array([5, 30]), "methods": {
        "minhash_lsh": {"recall": np.array([0.5, 1.0]), "hits": np.array([True, False, True]),
                        "hidden_pop": np.array([0, 12, 300])},
        "svd": {"recall": np.array([0.0, 1.0]), "hits": np.array([False, False, True]),
                "hidden_pop": np.array([0, 12, 300])}}}
    rp.plot_failure(plt, {"10k": data, "100k": None})
    for name in ["minhash_scale", "minhash_tune_tradeoff", "recall_by_length",
                 "recall_by_popularity"]:
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def test_missing_inputs_skip_without_error(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(rp, "FIGURES", tmp_path)
    rp.plot_scale(plt, None)
    rp.plot_tradeoff(plt, None)
    rp.plot_failure(plt, {"10k": None})
    assert list(tmp_path.iterdir()) == []


def test_final_configs_without_minhash_needs_no_best_json(tmp_path, monkeypatch):
    monkeypatch.setattr(fb, "BEST_JSON", tmp_path / "missing.json")
    monkeypatch.setattr(fb.minhash_flags, "__defaults__", (tmp_path / "missing.json",))
    configs = fb.final_configs(["svd", "popularity"])
    assert set(configs) == {"svd", "popularity"}
    with pytest.raises(SystemExit):
        fb.final_configs(["minhash_lsh"])
