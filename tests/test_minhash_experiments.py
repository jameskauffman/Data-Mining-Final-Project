"""Tests for the pure helpers in the M3, M5 and M6 scripts. No real data is used."""

import json

import numpy as np
import pandas as pd
import pytest

from notebooks import final_benchmark as fb
from notebooks import final_plots as fp
from notebooks import minhash_experiments as me


def tune_df():
    rows = [
        # size, n_hashes, bands, rows, max_cand, power, recall, query time
        ("full", 128, 128, 1, 1000, 1.0, 0.500, 0.020),
        ("full", 128, 64, 2, 1000, 1.0, 0.502, 0.005),   # within 0.005 and faster: wins
        ("full", 256, 256, 1, 1000, 1.0, 0.505, 0.050),   # best recall
        ("full", 128, 32, 4, 1000, 1.0, 0.100, 0.001),    # fast but far below
        ("100k", 128, 128, 1, 1000, 1.0, 0.400, 0.010),
    ]
    return pd.DataFrame(rows, columns=["size", "n_hashes", "bands", "rows", "max_candidates",
                                       "weight_power", "recall_mean", "mean_query_time_s"])


def test_grid_order_size_and_nesting():
    grid = me.grid_order()
    assert len(grid) == 3 * 4 * 4 * 2 == 96
    assert len(set(grid)) == 96
    assert grid[0][0] == 128 and grid[-1][0] == 64            # 128 first, 64 last
    assert [c[0] for c in grid] == sorted([c[0] for c in grid], key=me.N_HASHES_ORDER.index)
    assert {c[2] for c in grid} == {250, 1000, 4000, 0}       # 0 = no cap is in the grid


def test_pending_skips_done_and_keeps_order(tmp_path):
    grid = me.grid_order()
    done = {me.config_key("10k", *grid[0]), me.config_key("10k", *grid[5])}
    todo = me.pending_configs("10k", done)
    assert len(todo) == 94 and grid[0] not in todo and grid[5] not in todo
    assert todo == [c for c in grid if c not in (grid[0], grid[5])]
    # a different size has nothing done
    assert len(me.pending_configs("100k", done)) == 96


def test_done_keys_reads_csv(tmp_path):
    path = tmp_path / "tune.csv"
    assert me.done_keys(path) == set()
    pd.DataFrame([{"size": "10k", "n_hashes": 128, "rows": 2, "max_candidates": 0,
                   "weight_power": 2.0}]).to_csv(path, index=False)
    assert me.done_keys(path) == {me.config_key("10k", 128, 2, 0, 2.0)}


def test_pick_config_prefers_faster_within_tolerance():
    pick = me.pick_config(tune_df(), "full")
    assert (pick["n_hashes"], pick["rows"]) == (128, 2)       # 0.502 is within 0.005 of 0.505
    assert pick["validation_recall"] == pytest.approx(0.502)
    assert me.pick_config(tune_df(), "10k") is None


def test_pick_config_outside_tolerance_takes_best_recall():
    df = tune_df()
    df.loc[[0, 1], "recall_mean"] = 0.480                      # now 0.025 below the best
    pick = me.pick_config(df, "full")
    assert (pick["n_hashes"], pick["rows"]) == (256, 1)


def test_top_configs_sorted_and_limited():
    top = me.top_configs(tune_df(), "full", n=2)
    assert list(top["recall_mean"]) == [0.505, 0.502]


def test_run_command_carries_every_knob():
    cfg = {"n_hashes": 128, "bands": 64, "rows": 2, "max_candidates": 0, "weight_power": 2.0}
    cmd = me.run_command(cfg, "full", me.TEST, "out.csv", ["--measure-memory"], "recs.npy")
    joined = " ".join(cmd)
    assert "--method minhash_lsh" in joined and "--split-path data/processed/split.npz" in joined
    assert "--max-candidates 0" in joined and "--weight-power 2.0" in joined
    assert "--save-recs recs.npy" in joined and cmd[-1] == "--measure-memory" or "--measure-memory" in cmd


def test_count_runs(tmp_path):
    path = tmp_path / "scale.csv"
    assert me.count_runs(path, "10k") == 0
    pd.DataFrame({"size": ["10k", "10k", "full"]}).to_csv(path, index=False)
    assert me.count_runs(path, "10k") == 2 and me.count_runs(path, "full") == 1


def test_controlled_pairs_cover_jaccard_range():
    a, b = me.controlled_pairs(200)
    j = np.array([len(np.intersect1d(x, y)) / len(np.union1d(x, y)) for x, y in zip(a, b)])
    assert j.min() == 0.0 and 0.85 <= j.max() <= 0.95
    assert all(len(x) == 60 and len(y) == 60 for x, y in zip(a, b))


def test_s_curve_is_a_cdf_like_curve():
    s = np.linspace(0, 1, 11)
    p = me.s_curve(s, 32, 4)
    assert p[0] == 0 and p[-1] == 1 and np.all(np.diff(p) >= 0)
    assert me.s_curve(0.5, 128, 1) > me.s_curve(0.5, 32, 4)   # 128x1 catches more mid-Jaccard pairs


def test_load_config_requires_all_keys(tmp_path):
    good = tmp_path / "best.json"
    good.write_text(json.dumps({"n_hashes": 128, "bands": 64, "rows": 2, "max_candidates": 1000,
                                "weight_power": 1.0}))
    assert me._load_config(good)["rows"] == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"n_hashes": 128}))
    with pytest.raises(SystemExit):
        me._load_config(bad)


# ----- M5: final_benchmark -----

def bench_df():
    rows = []
    for method, base in [("svd", 0.5), ("popularity", 0.1)]:
        for size in ["10k", "full"]:
            for rep, t in enumerate([10.0, 12.0, 11.0]):
                rows.append({"method": method, "size": size, "fit_time_s": t,
                             "mean_query_time_s": 0.001 * (rep + 1), "peak_mem_mb": 100.0 + rep,
                             "index_size_mb": 5.0 if method == "svd" else np.nan,
                             "recall_mean": base, "recall_ci_low": base - 0.01,
                             "recall_ci_high": base + 0.01, "r_precision_mean": 0.1,
                             "r_precision_ci_low": 0.09, "r_precision_ci_high": 0.11,
                             "ndcg_mean": 0.2, "ndcg_ci_low": 0.19, "ndcg_ci_high": 0.21,
                             "hit_rate_mean": 0.6, "hit_rate_ci_low": 0.5, "hit_rate_ci_high": 0.7})
    return pd.DataFrame(rows)


def test_summarize_benchmark_medians_and_ranges():
    t = fb.summarize_benchmark(bench_df())
    assert len(t) == 4 and list(t["size"][:2]) == ["10k", "10k"]
    r = t[(t["method"] == "svd") & (t["size"] == "full")].iloc[0]
    assert r["repeats"] == 3 and r["fit_time_s"] == 11.0
    assert (r["fit_time_s_min"], r["fit_time_s_max"]) == (10.0, 12.0)
    assert r["mean_query_time_s"] == pytest.approx(0.002)
    assert r["recall_mean"] == 0.5 and r["recall_ci_low"] == pytest.approx(0.49)
    pop = t[t["method"] == "popularity"].iloc[0]
    assert np.isnan(pop["index_size_mb"])                      # methods with no index stay empty


def test_markdown_table_has_a_row_per_method_and_size():
    md = fb.markdown_table(fb.summarize_benchmark(bench_df()))
    lines = md.strip().splitlines()
    assert len(lines) == 2 + 4
    assert "0.500 (0.490-0.510)" in md and "| svd | full | 11.0 |" in md


def test_plan_runs_resumes_and_orders():
    configs = {"popularity": [], "svd": [], "random": []}
    todo = fb.plan_runs(configs, ["10k"], 3, lambda m, s: 0)
    assert len(todo) == 9
    assert [m for m, _, r in todo if r == 0] == ["random", "popularity", "svd"]  # fixed order
    # svd already has 2 repeats at 10k, so only repeat index 2 remains for it
    todo = fb.plan_runs(configs, ["10k"], 3, lambda m, s: 2 if m == "svd" else 3)
    assert todo == [("svd", "10k", 2)]


def test_runs_done_counts_rows(tmp_path):
    path = tmp_path / "b.csv"
    assert fb.runs_done(path, "svd", "10k") == 0
    bench_df().to_csv(path, index=False)
    assert fb.runs_done(path, "svd", "10k") == 3 and fb.runs_done(path, "random", "10k") == 0


def test_run_command_uses_test_split_and_memory_flag():
    cmd = fb.run_command("svd", "full", ["--rank", "256"])
    assert "data/processed/split.npz" in cmd and "--measure-memory" in cmd
    assert cmd[cmd.index("--method") + 1] == "svd" and "--rank" in cmd
    assert "split_val" not in " ".join(cmd)                    # timed runs never use validation


def test_minhash_flags_reads_best_json(tmp_path):
    path = tmp_path / "best.json"
    path.write_text(json.dumps({"n_hashes": 256, "bands": 256, "rows": 1, "max_candidates": 0,
                                "weight_power": 2.0}))
    flags = fb.minhash_flags(path)
    assert flags[flags.index("--n-hashes") + 1] == "256"
    assert flags[flags.index("--max-candidates") + 1] == "0"
    with pytest.raises(SystemExit):
        fb.minhash_flags(tmp_path / "missing.json")


# ----- M6: final_plots -----

def test_positive_for_log_drops_nan_and_zero():
    assert list(fp.positive_for_log([1.0, 0.0, np.nan, -1, 5])) == [True, False, False, False, True]


def test_all_four_figures_are_written(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(fp, "FIGURES", tmp_path)
    table = fb.summarize_benchmark(bench_df())
    for fn in (fp.cost_vs_size, fp.recall_vs_size, fp.recall_vs_cost_1m, fp.metrics_1m):
        fn(plt, table)
    for name in ["cost_vs_size", "recall_vs_size", "recall_vs_cost_1m", "metrics_1m"]:
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def test_minhash_figures_are_written(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(me, "FIGURES", tmp_path)
    monkeypatch.setattr(me, "RESULTS", tmp_path)               # no M4 files here: F1/F5 degrade
    df = tune_df()
    picked = {"n_hashes": 128, "bands": 64, "rows": 2}
    me._plot_s_curve(plt, picked)
    me._plot_heatmap(plt, df, ["10k", "100k", "full"])
    me._plot_max_candidates(plt, df, picked, ["10k", "100k", "full"])
    me._plot_jaccard_estimate(plt, n_pairs=100)
    me._plot_neighbor_recall(plt, ["10k"])
    for name in ["minhash_s_curve", "minhash_tune_heatmap", "minhash_max_candidates",
                 "minhash_jaccard_estimate"]:
        assert (tmp_path / f"{name}.png").stat().st_size > 0
    assert not (tmp_path / "minhash_neighbor_recall.png").exists()


def test_neighbor_recall_figure_one_panel_per_banding(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(me, "FIGURES", tmp_path)
    monkeypatch.setattr(me, "RESULTS", tmp_path)
    rows = [{"size": size, "n_hashes": nh, "bands": b, "rows": r, "n_neighbors": n,
             "neighbor_recall": 0.9 / r, "median_candidates": 100.0}
            for size in ("10k", "100k") for nh, b, r in ((128, 64, 2), (128, 128, 1))
            for n in (10, 50)]
    pd.DataFrame(rows).to_csv(tmp_path / "minhash_neighbor_recall.csv", index=False)
    me._plot_neighbor_recall(plt, ["10k", "100k", "full"])
    assert (tmp_path / "minhash_neighbor_recall.png").stat().st_size > 0
