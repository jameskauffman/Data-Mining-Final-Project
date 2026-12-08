"""Cross-method figures F6 to F9 from results/final_benchmark.csv (docs/minhash_plan.md, M6).

    python -m notebooks.final_plots

Writes figures/cost_vs_size.png, recall_vs_size.png, recall_vs_cost_1m.png, metrics_1m.png.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from notebooks.final_benchmark import BENCH_CSV, METHOD_ORDER, summarize_benchmark
from notebooks.plot_style import METHOD_COLORS, METHOD_LABELS, METHOD_MARKERS, SIZE_TO_N

FIGURES = Path("figures")

COST_PANELS = [
    ("fit_time_s", "fit time (s)"),
    ("mean_query_time_s", "query time per playlist (s)"),
    ("peak_mem_mb", "peak memory added (MB)"),
    ("index_size_mb", "index size (MB)"),
]


def methods_in(table):
    """Methods present in the table, in the fixed plotting order."""
    return [m for m in METHOD_ORDER if (table["method"] == m).any()]


def method_series(table, method):
    """The rows of one method, sorted by playlist count, with a numeric `n` column."""
    d = table[table["method"] == method].copy()
    d["n"] = d["size"].map(SIZE_TO_N)
    return d.sort_values("n")


def positive_for_log(values):
    """Mask of values that can sit on a log axis (finite and > 0)."""
    v = np.asarray(values, dtype=float)
    return np.isfinite(v) & (v > 0)


def cost_vs_size(plt, table):
    """F6. Four log-log panels, one line per method, error bars = min/max of the repeats."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, (col, label) in zip(axes, COST_PANELS):
        for method in methods_in(table):
            d = method_series(table, method)
            ok = positive_for_log(d[col])
            if not ok.any():
                continue
            d = d[ok]
            err = [d[col] - d[col + "_min"], d[col + "_max"] - d[col]]
            ax.errorbar(d["n"], d[col], yerr=err, marker=METHOD_MARKERS[method], capsize=3,
                        color=METHOD_COLORS[method], label=METHOD_LABELS[method])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("playlists")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    fig.suptitle("Cost as the data grows (test split, median of repeats, bars = min/max)")
    fig.tight_layout()
    fig.savefig(FIGURES / "cost_vs_size.png", dpi=150)
    plt.close(fig)


def recall_vs_size(plt, table):
    """F7. Recall@500 with 95% CI vs size, one line per method."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for method in methods_in(table):
        d = method_series(table, method)
        err = [d["recall_mean"] - d["recall_ci_low"], d["recall_ci_high"] - d["recall_mean"]]
        ax.errorbar(d["n"], d["recall_mean"], yerr=err, marker=METHOD_MARKERS[method], capsize=3,
                    color=METHOD_COLORS[method], label=METHOD_LABELS[method])
    ax.set_xscale("log")
    ax.set_xlabel("playlists")
    ax.set_ylabel("Recall@500 (test, 95% CI)")
    ax.set_title("Accuracy as the data grows")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "recall_vs_size.png", dpi=150)
    plt.close(fig)


def recall_vs_cost_1m(plt, table):
    """F8. At 1M: Recall@500 vs mean query time, marker area = peak memory, labeled."""
    d = table[table["size"] == "full"]
    d = d[positive_for_log(d["mean_query_time_s"])]
    if d.empty:
        print("no 1M rows, F8 skipped")
        return
    mem = pd.to_numeric(d["peak_mem_mb"], errors="coerce").fillna(0).to_numpy()
    area = 60 + 1200 * mem / max(mem.max(), 1)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for (_, r), a in zip(d.iterrows(), area):
        ax.scatter(r["mean_query_time_s"], r["recall_mean"], s=a, color=METHOD_COLORS[r["method"]],
                   alpha=0.7, edgecolor="black")
        ax.annotate(METHOD_LABELS[r["method"]], (r["mean_query_time_s"], r["recall_mean"]),
                    textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("mean query time per playlist (s, log scale)")
    ax.set_ylabel("Recall@500 (test)")
    ax.set_title("1M playlists: accuracy vs query cost (marker area = peak memory added)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "recall_vs_cost_1m.png", dpi=150)
    plt.close(fig)


def metrics_1m(plt, table):
    """F9. Grouped bars of the four metrics at 1M with CI, one bar per method."""
    d = table[table["size"] == "full"]
    if d.empty:
        print("no 1M rows, F9 skipped")
        return
    metrics = [("recall", "Recall@500"), ("r_precision", "R-precision"),
               ("ndcg", "NDCG@500"), ("hit_rate", "Hit rate@500")]
    methods = methods_in(d)
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, method in enumerate(methods):
        r = d[d["method"] == method].iloc[0]
        xs = np.arange(len(metrics)) + i * width - 0.4 + width / 2
        means = np.array([r[f"{m}_mean"] for m, _ in metrics])
        lows = np.array([r[f"{m}_ci_low"] for m, _ in metrics])
        highs = np.array([r[f"{m}_ci_high"] for m, _ in metrics])
        ax.bar(xs, means, width, yerr=[means - lows, highs - means], capsize=2,
               color=METHOD_COLORS[method], label=METHOD_LABELS[method])
    ax.set_xticks(range(len(metrics)), [label for _, label in metrics])
    ax.set_ylabel("score (test, 95% CI)")
    ax.set_title("All four metrics at 1M playlists")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / "metrics_1m.png", dpi=150)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    table = summarize_benchmark(pd.read_csv(BENCH_CSV))
    cost_vs_size(plt, table)
    recall_vs_size(plt, table)
    recall_vs_cost_1m(plt, table)
    metrics_1m(plt, table)
    print(f"Saved F6 to F9 to {FIGURES}/")


if __name__ == "__main__":
    main()
