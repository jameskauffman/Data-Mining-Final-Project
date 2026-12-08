"""Report figures for the MinHash/LSH part that minhash_experiments.py `plot` does not make.

Run from the repo root after the runs they read from exist (each figure is skipped, with a
message, if its input is missing):

    python -m notebooks.minhash_report_plots scale      # F11, after minhash_experiments scale/ablation
    python -m notebooks.minhash_report_plots tradeoff   # F12, after minhash_experiments tune
    python -m notebooks.minhash_report_plots failure    # F10, after scale or final_benchmark run
    python -m notebooks.minhash_report_plots all

F10 recall_by_length.png, recall_by_popularity.png
        Test-split Recall@500 by how many tracks the query shows the method, and the share of
        hidden tracks recovered by how popular they are in the training matrix. One panel per
        size, one bar per method whose recommendations were saved (results/recs/).
F11 minhash_scale.png
        The picked MinHash config at 10k, 100k, 1M (test split): recall with 95% CI (with and
        without the rare-track filter), fit time, query time, and memory (peak RSS added,
        index size, tracemalloc peak).
F12 minhash_tune_tradeoff.png
        Every validation tuning config: Recall@500 vs mean query time, one panel per size,
        with the config picked by the fixed rule marked.

Popularity counts come from the training matrix of the run (hidden tracks removed), never
from tracks.parquet, so the hidden tracks do not decide their own bin.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from notebooks.final_benchmark import METHOD_ORDER
from notebooks.minhash_experiments import pick_config
from notebooks.plot_style import METHOD_COLORS, METHOD_LABELS, SIZE_TO_N
from src.metrics import PAD, bootstrap_ci, per_playlist_metrics
from src.split import SEED

RESULTS = Path("results")
FIGURES = Path("figures")
RECS = RESULTS / "recs"
TEST = "data/processed/split.npz"
PROCESSED = Path("data/processed")
SIZES = ["10k", "100k", "full"]
SIZE_LABEL = {"10k": "10k", "100k": "100k", "full": "1M"}

# Query length = tracks the method actually sees (visible tracks left after the filter).
LENGTH_EDGES = [0, 10, 20, 50, 100, np.inf]
LENGTH_LABELS = ["<10", "10-19", "20-49", "50-99", "100+"]
# Popularity = training playlists containing the hidden track. 0 means the rare-track
# filter removed it (fewer than 5 training playlists), so no method can recommend it.
POP_EDGES = [0, 1, 20, 100, 1000, np.inf]
POP_LABELS = ["<5 (filtered)", "5-19", "20-99", "100-999", "1,000+"]


# ---------------------------------------------------------------------------
# Pure helpers (unit tested without the real data)
# ---------------------------------------------------------------------------

def bin_index(values, edges):
    """Bin number of each value for half-open bins [edges[i], edges[i+1])."""
    return np.digitize(np.asarray(values, dtype=float), edges[1:-1], right=False)


def recall_by_bin(per_query_recall, bins, n_bins, seed=SEED):
    """Mean, 95% CI low/high, and count of per-query recall in each bin (NaN if empty)."""
    out = np.full((n_bins, 3), np.nan)
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        vals = per_query_recall[bins == b]
        counts[b] = len(vals)
        if len(vals):
            out[b] = bootstrap_ci(vals, seed=seed)
    return out, counts


def hidden_hits(recs, hidden):
    """One 0/1 value per (query, hidden track) pair: was that hidden track recommended?

    Returns (hit array, the hidden track index of each pair), both flat.
    """
    hits, tracks = [], []
    for r, h in zip(recs, hidden):
        r = r[r != PAD]
        hits.append(np.isin(h, r))
        tracks.append(np.asarray(h))
    if not hits:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64)
    return np.concatenate(hits), np.concatenate(tracks)


def find_recs(size, recs_dir=RECS):
    """{method: path} of saved test-split recommendations for one size.

    Uses results/recs/final_<method>_<size>.npy (final_benchmark run). For MinHash it
    falls back to results/recs/minhash_<size>.npy (minhash_experiments scale).
    """
    recs_dir = Path(recs_dir)
    found = {}
    for method in METHOD_ORDER:
        path = recs_dir / f"final_{method}_{size}.npy"
        if path.exists():
            found[method] = path
    fallback = recs_dir / f"minhash_{size}.npy"
    if "minhash_lsh" not in found and fallback.exists():
        found["minhash_lsh"] = fallback
    return found


def median_by_size(df, col):
    """Median, min and max of one column per size, in size order (sizes with data only)."""
    rows = []
    for size in SIZES:
        vals = pd.to_numeric(df.loc[df["size"] == size, col], errors="coerce").dropna()
        if len(vals):
            rows.append((SIZE_TO_N[size], vals.median(), vals.min(), vals.max()))
    return pd.DataFrame(rows, columns=["n", "median", "min", "max"])


# ---------------------------------------------------------------------------
# F10: failure analysis from saved recommendations
# ---------------------------------------------------------------------------

def failure_data(size):
    """Per-method per-query recall, query lengths, and per-hidden-track hits for one size.

    Returns None if no recommendations are saved for this size.
    """
    from src.metrics import assert_valid_recommendations
    from src.run_experiment import prepare_run
    from src.split import MIN_TRACK_COUNT

    paths = find_recs(size)
    if not paths:
        return None
    prep = prepare_run(size, TEST, PROCESSED, MIN_TRACK_COUNT)
    hidden = prep.split.hidden
    query_len = np.diff(prep.queries.indptr)
    pop = np.asarray(prep.X_train.sum(axis=0)).ravel()  # training counts, filter applied
    methods = {}
    for method, path in paths.items():
        recs = np.load(path)
        # Refuses recs from another split or size instead of plotting nonsense.
        assert_valid_recommendations(recs, prep.queries, k=recs.shape[1])
        recall = per_playlist_metrics(recs, hidden)["recall"]
        hits, tracks = hidden_hits(recs, hidden)
        methods[method] = {"recall": recall, "hits": hits, "hidden_pop": pop[tracks]}
    return {"query_len": query_len, "methods": methods}


def _grouped_bars(ax, labels, per_method, counts, ylabel):
    """per_method: {method: (n_bins, 3) array of mean, low, high}."""
    methods = [m for m in METHOD_ORDER if m in per_method]
    width = 0.8 / max(len(methods), 1)
    x = np.arange(len(labels))
    for i, method in enumerate(methods):
        stats = per_method[method]
        xs = x + i * width - 0.4 + width / 2
        mean = np.nan_to_num(stats[:, 0])
        err = np.nan_to_num([stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]])
        ax.bar(xs, mean, width, yerr=err, capsize=2, color=METHOD_COLORS[method],
               label=METHOD_LABELS[method])
    ax.set_xticks(x, [f"{lab}\n(n={c:,})" for lab, c in zip(labels, counts)], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, axis="y")


def plot_failure(plt, data_by_size):
    """F10. Two figures, one panel per size."""
    sizes = [s for s in SIZES if data_by_size.get(s)]
    if not sizes:
        print("no saved recommendations in results/recs/: F10 skipped "
              "(run minhash_experiments scale or final_benchmark run first)")
        return
    for name, title in [("recall_by_length", "Recall@500 by query length"),
                        ("recall_by_popularity", "Hidden tracks recovered by popularity")]:
        fig, axes = plt.subplots(1, len(sizes), figsize=(5.5 * len(sizes), 4), squeeze=False)
        for ax, size in zip(axes[0], sizes):
            data = data_by_size[size]
            per_method, counts = {}, None
            for method, d in data["methods"].items():
                if name == "recall_by_length":
                    bins = bin_index(data["query_len"], LENGTH_EDGES)
                    per_method[method], counts = recall_by_bin(d["recall"], bins,
                                                               len(LENGTH_LABELS))
                else:
                    bins = bin_index(d["hidden_pop"], POP_EDGES)
                    per_method[method], counts = recall_by_bin(d["hits"].astype(float), bins,
                                                               len(POP_LABELS))
            if name == "recall_by_length":
                _grouped_bars(ax, LENGTH_LABELS, per_method, counts,
                              "Recall@500 (test, 95% CI)")
                ax.set_xlabel("tracks the query shows the method (after the rare-track filter)")
            else:
                _grouped_bars(ax, POP_LABELS, per_method, counts,
                              "share of hidden tracks recovered (95% CI)")
                ax.set_xlabel("training playlists containing the hidden track")
            ax.set_title(f"{SIZE_LABEL[size]} playlists")
        axes[0][0].legend(fontsize=8)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(FIGURES / f"{name}.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# F11: MinHash scaling (test split)
# ---------------------------------------------------------------------------

def _read(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() and path.stat().st_size else None


def plot_scale(plt, scale_df, ablation_df=None, trace_df=None):
    """F11. Recall, fit time, query time, and memory vs size for the picked config."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    if scale_df is None or scale_df.empty:
        print("results/minhash_scale.csv not found: F11 skipped "
              "(run minhash_experiments scale first)")
        return
    color = METHOD_COLORS["minhash_lsh"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9))

    ax = axes[0]
    for df, label, style in [(scale_df, "tracks in >= 5 playlists (main)", "-"),
                             (ablation_df, "all tracks (no filter)", "--")]:
        if df is None or df.empty:
            continue
        d = df.groupby("size", sort=False).first().reindex(SIZES).dropna(subset=["recall_mean"])
        n = d.index.map(SIZE_TO_N)
        ax.errorbar(n, d["recall_mean"], yerr=[d["recall_mean"] - d["recall_ci_low"],
                                              d["recall_ci_high"] - d["recall_mean"]],
                    fmt=style, marker="o", capsize=3, color=color, label=label)
    ax.set_ylabel("Recall@500 (test, 95% CI)")
    ax.legend(fontsize=8)

    for ax, col, label, scale in [(axes[1], "fit_time_s", "fit time (s)", 1),
                                  (axes[2], "mean_query_time_s", "query time (ms/playlist)", 1e3)]:
        m = median_by_size(scale_df, col)
        ax.errorbar(m["n"], m["median"] * scale,
                    yerr=[(m["median"] - m["min"]) * scale, (m["max"] - m["median"]) * scale],
                    marker="o", capsize=3, color=color)
        ax.set_yscale("log")
        ax.set_ylabel(label)

    ax = axes[3]
    series = [(scale_df, "peak_mem_mb", "peak RSS added", "o", "-"),
              (scale_df, "index_size_mb", "index size", "s", "--"),
              (trace_df, "tracemalloc_peak_mb", "tracemalloc peak", "^", ":")]
    for df, col, label, marker, style in series:
        if df is None or col not in df.columns:
            continue
        m = median_by_size(df, col)
        m = m[m["median"] > 0]
        if not m.empty:
            hollow = col == "tracemalloc_peak_mb"  # usually sits right on the RSS point
            ax.plot(m["n"], m["median"], style, marker=marker, color=color, label=label,
                    markersize=10 if hollow else 6,
                    markerfacecolor="none" if hollow else color)
    ax.set_yscale("log")
    ax.set_ylabel("memory (MB)")
    ax.legend(fontsize=8)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(list(SIZE_TO_N.values()), ["10k", "100k", "1M"])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("playlists")
        ax.grid(alpha=0.3, which="both")
    fig.suptitle("MinHash/LSH, picked config, test split (median of repeats, bars = min/max)")
    fig.tight_layout()
    fig.savefig(FIGURES / "minhash_scale.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# F12: tuning trade-off (validation split)
# ---------------------------------------------------------------------------

def plot_tradeoff(plt, tune_df, picked=None):
    """F12. Every tuning config: validation recall vs query time, pick marked per size."""
    if tune_df is None or tune_df.empty:
        print("results/minhash_tune.csv not found: F12 skipped")
        return
    sizes = [s for s in SIZES if (tune_df["size"] == s).any()]
    row_colors = {1: "#0072B2", 2: "#009E73", 3: "#E69F00", 4: "#CC79A7"}
    hash_markers = {64: "s", 128: "o", 256: "^"}
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.2 * len(sizes), 4.2), squeeze=False)
    for ax, size in zip(axes[0], sizes):
        d = tune_df[tune_df["size"] == size]
        for (nh, rows), g in d.groupby(["n_hashes", "rows"]):
            ax.scatter(g["mean_query_time_s"] * 1e3, g["recall_mean"], s=22, alpha=0.75,
                       color=row_colors.get(int(rows), "#999999"),
                       marker=hash_markers.get(int(nh), "o"),
                       label=f"{int(nh)} hashes, {int(nh) // int(rows)}x{int(rows)}")
        pick = pick_config(tune_df, size)
        match = d[(d["n_hashes"] == pick["n_hashes"]) & (d["rows"] == pick["rows"])
                  & (d["max_candidates"] == pick["max_candidates"])
                  & (d["weight_power"] == pick["weight_power"])].iloc[0]
        ax.scatter(match["mean_query_time_s"] * 1e3, match["recall_mean"], s=220,
                   facecolors="none", edgecolors="black", linewidths=1.5,
                   label="rule's pick at this size")
        if picked is not None and size != picked.get("size_picked_on", "full"):
            final = d[(d["n_hashes"] == picked["n_hashes"]) & (d["rows"] == picked["rows"])
                      & (d["max_candidates"] == picked["max_candidates"])
                      & (d["weight_power"] == picked["weight_power"])]
            if not final.empty:
                ax.scatter(final["mean_query_time_s"] * 1e3, final["recall_mean"], s=160,
                           marker="*", color="black", label="final config (picked at 1M)")
        ax.set_xscale("log")
        ax.set_xlabel("mean query time (ms/playlist, log)")
        ax.set_ylabel("Recall@500 (validation)")
        ax.set_title(f"{SIZE_LABEL[size]} playlists ({len(d)} configs)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("MinHash/LSH tuning: accuracy vs query cost\n"
                 "(color = rows per band, shape = n_hashes)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "minhash_tune_tradeoff.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figure", choices=["scale", "tradeoff", "failure", "all"])
    parser.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES,
                        help="sizes for the failure figures (1M loads the full matrix)")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES.mkdir(exist_ok=True)

    if args.figure in ("scale", "all"):
        plot_scale(plt, _read(RESULTS / "minhash_scale.csv"),
                   _read(RESULTS / "minhash_ablation.csv"),
                   _read(RESULTS / "minhash_tracemalloc.csv"))
    if args.figure in ("tradeoff", "all"):
        best = RESULTS / "minhash_best.json"
        plot_tradeoff(plt, _read(RESULTS / "minhash_tune.csv"),
                      json.loads(best.read_text()) if best.exists() else None)
    if args.figure in ("failure", "all"):
        plot_failure(plt, {s: failure_data(s) for s in args.sizes})
    print(f"Done. Figures in {FIGURES}/")


if __name__ == "__main__":
    main()
