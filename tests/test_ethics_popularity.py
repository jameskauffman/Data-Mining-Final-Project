import numpy as np

from notebooks.ethics_popularity import POP_EDGES, find_recs, plot, recovered_by_popularity


def test_recovered_by_popularity_counts_hits_per_bucket():
    # Songs 0..5 with popularity 2 (filtered), 10, 50, 500, 5000, 20000.
    pop = np.array([2, 10, 50, 500, 5000, 20000])
    hidden = [np.array([0, 1, 3]), np.array([2, 4, 5])]
    recs = np.array([[1, 3, -1], [5, 3, -1]])  # query 2 finds song 5, and song 3 is not hidden there
    share, n, below = recovered_by_popularity(recs, hidden, pop)
    # Buckets 5-99: songs 1, 2 (1 found). 100-999: song 3 (found). 1k-10k: song 4 (missed).
    # 10k+: song 5 (found).
    assert n.tolist() == [2, 1, 1, 1]
    assert np.allclose(share, [0.5, 1.0, 0.0, 1.0])
    assert below == 1 / 6


def test_padding_never_counts_as_a_hit_and_empty_bucket_is_nan():
    pop = np.array([10, 10, 10])
    hidden = [np.array([0, 1])]
    recs = np.array([[-1, -1, 2]])
    share, n, below = recovered_by_popularity(recs, hidden, pop)
    assert n.tolist() == [2, 0, 0, 0]
    assert share[0] == 0.0
    assert np.isnan(share[1:]).all()
    assert below == 0.0


def test_find_recs_prefers_benchmark_file_and_skips_missing(tmp_path):
    np.save(tmp_path / "final_svd_full.npy", np.zeros((1, 1)))
    np.save(tmp_path / "svd_full_test.npy", np.zeros((1, 1)))
    np.save(tmp_path / "minhash_lsh_full_test.npy", np.zeros((1, 1)))
    found = find_recs("full", ["minhash_lsh", "frequent_itemsets", "svd"], tmp_path)
    assert found["svd"].name == "final_svd_full.npy"
    assert found["minhash_lsh"].name == "minhash_lsh_full_test.npy"
    assert "frequent_itemsets" not in found


def test_plot_writes_a_png(tmp_path):
    shares = {"svd": np.array([0.1, 0.4, 0.6, 0.8]), "minhash_lsh": np.array([0.2, np.nan, 0.5, 0.9])}
    out = tmp_path / "fig.png"
    plot(shares, [10, 20, 30, 40], 0.05, "full", out)
    assert out.stat().st_size > 0
    assert len(POP_EDGES) == 5
