"""Tests for the kNN sweep helpers in notebooks/svd_experiments.py, on small fake data."""

import numpy as np
import scipy.sparse as sp

from notebooks.svd_experiments import (FINAL, POP_LABELS, final_command, frac_low_overlap,
                                       knn_rows, length_bins, paired_recall_diff,
                                       plot_knn_gain, plot_popularity, plot_recall_by_length,
                                       plot_recall_vs_k, popularity_shares, recall_by_group,
                                       recs_path, elbow_curve, plot_synthetic_elbow,
                                       mixed_theme_playlists, dimension_gains)
from src.run_experiment import prepare_run
from src.split import make_split, save_split

from conftest import make_playlists


def _write_processed(tmp_path, X):
    processed = tmp_path / "processed"
    processed.mkdir()
    sp.save_npz(processed / "playlists_10k.npz", X)
    save_split(processed / "split_val.npz", make_split(X, n_test=20, min_len=10, seed=2026))
    return processed


def test_knn_rows_scores_plain_and_every_m_on_one_fit(tmp_path):
    X = make_playlists()
    processed = _write_processed(tmp_path, X)
    prep = prepare_run("10k", processed / "split_val.npz", processed)
    rows = knn_rows(prep.X_train, prep.queries, prep.split.hidden, rank=8, neighbors=[5, 20], k=50)
    assert [r["neighbors"] for r in rows] == [0, 5, 20]  # 0 is plain SVD
    assert len({r["fit_time_s"] for r in rows}) == 1  # one fit shared by all rows
    for r in rows:
        assert 0 <= r["recall_mean"] <= 1
        assert 0 <= r["frac_short_lists"] <= 1
    assert rows[0]["frac_low_overlap_with_plain"] == 0  # plain compared with itself


def test_frac_low_overlap_counts_out_of_k():
    a = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, -1, -1]])
    b = np.array([[1, 2, 3, 9], [1, 7, 8, 9], [1, 2, 5, 6]])
    # shared: 3 of 4 (fine), 1 of 4 (low), 2 of 4 (exactly half, not less, so fine)
    assert frac_low_overlap(a, b) == 1 / 3


def test_benchmark_keeps_svd_knn_apart_from_svd(tmp_path, monkeypatch):
    """svd and svd_knn get their own summary rows and their own line in every figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    import notebooks.final_benchmark as fb
    import notebooks.final_plots as fp
    from notebooks.plot_style import METHOD_COLORS, METHOD_LABELS, METHOD_MARKERS

    rows = []
    for method, recall in [("svd", 0.53), ("svd_knn", 0.49)]:
        for size in ["10k", "100k", "full"]:
            row = {"method": method, "size": size, "fit_time_s": 1.0, "mean_query_time_s": 0.01,
                   "peak_mem_mb": 100.0, "index_size_mb": float("nan")}
            for m in ["recall", "r_precision", "ndcg", "hit_rate"]:
                row.update({f"{m}_mean": recall, f"{m}_ci_low": recall - 0.02,
                            f"{m}_ci_high": recall + 0.02})
            rows.append(row)
    table = fb.summarize_benchmark(pd.DataFrame(rows))
    assert set(table["method"]) == {"svd", "svd_knn"} and len(table) == 6
    assert "| svd_knn | full |" in fb.markdown_table(table)
    for style in (METHOD_COLORS, METHOD_LABELS, METHOD_MARKERS):
        assert "svd_knn" in style
    monkeypatch.setattr(fp, "FIGURES", tmp_path)
    for draw in (fp.cost_vs_size, fp.recall_vs_size, fp.recall_vs_cost_1m, fp.metrics_1m):
        draw(plt, table)
    assert len(list(tmp_path.glob("*.png"))) == 4
    plt.close("all")


def test_paired_recall_diff_is_query_by_query():
    hidden = [np.array([1, 2]), np.array([3, 4]), np.array([5, 6])]
    a = np.array([[1, 2], [3, 9], [7, 8]])  # recall 1, 0.5, 0
    b = np.array([[1, 9], [3, 4], [7, 8]])  # recall 0.5, 1, 0
    out = paired_recall_diff(a, b, hidden)
    assert out["recall_diff_mean"] == 0  # +0.5, -0.5, 0
    assert out["n_better"] == 1 and out["n_worse"] == 1
    assert out["recall_diff_ci_low"] < 0 < out["recall_diff_ci_high"]
    same = paired_recall_diff(a, a, hidden)
    assert same["recall_diff_ci_low"] == same["recall_diff_ci_high"] == 0


def test_final_runs_the_test_split_without_timing_flags():
    for method in FINAL:
        cmd = final_command(method, "100k")
        assert cmd[cmd.index("--split-path") + 1] == "data/processed/split.npz"
        assert cmd[cmd.index("--method") + 1] == method
        assert "--measure-memory" not in cmd  # accuracy only; timing is the final benchmark's
    assert "--svd-neighbors" in final_command("svd_knn", "10k")
    assert "--svd-neighbors" not in final_command("svd", "10k")


def test_final_configs_match_the_benchmark(monkeypatch):
    """The test-split accuracy and the benchmark timing must be of the same configs."""
    import notebooks.final_benchmark as fb
    monkeypatch.setattr(fb, "minhash_flags", lambda: [])  # MinHash's file isn't needed here
    bench = fb.final_configs()
    for method, flags in FINAL.items():
        assert bench[method] == flags


def test_plot_recall_vs_k_draws_every_variant(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd

    def rows(**fixed):
        return [{"rank": k, "recall_mean": 0.4, "recall_ci_low": 0.38, "recall_ci_high": 0.42,
                 **fixed} for k in (32, 64)]
    tune = pd.DataFrame(rows(size="100k", weighting="idf") + rows(size="100k", weighting="none"))
    knn = pd.DataFrame(rows(size="100k", neighbors=200) + rows(size="100k", neighbors=50))
    path = plot_recall_vs_k(tune, knn, "100k", tmp_path / "fig.png")
    assert path.exists() and path.stat().st_size > 0
    # no kNN at this size is fine too
    assert plot_recall_vs_k(tune.assign(size="full"), knn, "full", tmp_path / "f2.png").exists()


def test_final_command_can_save_recs():
    cmd = final_command("svd", "full", save_recs=recs_path("svd", "full"))
    assert cmd[cmd.index("--save-recs") + 1].endswith("recs/svd_full_test.npy")
    assert "--save-recs" not in final_command("svd", "full")


def test_length_bins_split_into_equal_groups():
    lengths = np.arange(10, 110)  # 100 playlists of length 10..109
    groups, order = length_bins(lengths)
    assert len(order) == 4
    assert all((groups == g).sum() == 25 for g in order)
    assert order[0].startswith("10-") and groups[0] == order[0] and groups[-1] == order[-1]


def test_recall_by_group_averages_within_each_group():
    hidden = [np.array([1, 2]), np.array([3, 4]), np.array([5, 6])]
    recs = np.array([[1, 2], [3, 9], [7, 8]])  # recall 1, 0.5, 0
    t = recall_by_group(recs, hidden, np.array(["a", "a", "b"]), ["a", "b"])
    assert t["recall_mean"].tolist() == [0.75, 0.0]
    assert t["n"].tolist() == [2, 1]


def test_popularity_shares_buckets_by_tens_and_skips_padding():
    counts = np.array([0, 5, 50, 500, 5_000, 50_000])
    sh = popularity_shares(np.array([0, 1, 2, 3, 4, 5, -1, -1]), counts)
    assert np.allclose(sh, [2 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6])
    assert len(sh) == len(POP_LABELS) and np.isclose(sh.sum(), 1)


def test_extra_figures_draw(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd

    t = pd.DataFrame({"group": ["10-20 songs", "21-50 songs"], "n": [5, 5],
                      "recall_mean": [0.4, 0.5], "recall_ci_low": [0.3, 0.4],
                      "recall_ci_high": [0.5, 0.6]})
    assert plot_recall_by_length({"SVD, idf, k = 256": t, "SVD + kNN, k = 64": t},
                                 tmp_path / "a.png").exists()
    sh = np.full(len(POP_LABELS), 0.2)
    assert plot_popularity({"held-out songs (truth)": sh, "SVD, idf, k = 256": sh,
                            "SVD + kNN, k = 64": sh}, tmp_path / "b.png").exists()
    knn = pd.DataFrame({"size": "100k", "neighbors": 200, "rank": [32, 64],
                        "recall_diff_mean": [0.05, 0.02], "recall_diff_ci_low": [0.04, 0.01],
                        "recall_diff_ci_high": [0.06, 0.03]})
    assert plot_knn_gain(knn, tmp_path / "c.png").exists()


def test_elbow_curve_matches_the_full_svd():
    A = make_playlists(n_rows=80, n_tracks=50, max_len=30)
    s = np.linalg.svd(A.toarray(), compute_uv=False)
    assert np.allclose(elbow_curve(A, 10), np.cumsum(s[:10] ** 2) / A.nnz, rtol=1e-3)


def test_mixed_theme_playlists_shape_and_mix():
    clean = mixed_theme_playlists(0.0, n=300)
    assert clean.shape == (300, 6 * 400 + 3000)
    assert (np.diff(clean.indptr) == 30).all()
    assert clean.indices.max() < 6 * 400  # clean playlists never use the extra songs
    mixed = mixed_theme_playlists(0.3, n=300)
    assert (np.diff(mixed.indptr) <= 30).all() and mixed.indices.max() >= 6 * 400


def test_dimension_gains_add_up_to_the_elbow_curve():
    A = make_playlists(n_rows=80, n_tracks=50, max_len=30)
    assert np.allclose(np.cumsum(dimension_gains(A, 8)), elbow_curve(A, 8))


def test_synthetic_elbow_appears_only_with_clean_themes(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    path, gains = plot_synthetic_elbow(tmp_path / "elbow.png", max_k=8)
    assert path.exists()
    assert gains[0.0][5] / gains[0.0][6] > 5  # clean: sharp drop after k = 6
    assert gains[0.3][5] / gains[0.3][6] < 1.5  # 30% popular: no drop at k = 6
