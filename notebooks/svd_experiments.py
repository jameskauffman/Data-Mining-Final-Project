"""Every SVD run the final report needs, plus the plots.

Each run is its own `python -m src.run_experiment` call, so it gets a fresh process and
the memory number only counts that run.

Run from the repo root, in this order:

    python -m notebooks.svd_experiments tune               # 100k, validation split
    python -m notebooks.svd_experiments tune --size full --ranks 128 256 --weightings <best>
    python -m notebooks.svd_experiments scale --rank <best k> --weighting <best>
    python -m notebooks.svd_experiments power              # power method vs scipy timing
    python -m notebooks.svd_experiments knn-tune           # kNN in SVD space, 100k, validation
    python -m notebooks.svd_experiments final --sizes 10k 100k   # test split, accuracy only
    python -m notebooks.svd_experiments final --sizes full
    python -m notebooks.svd_experiments plot               # recall figures only
    python -m notebooks.svd_experiments recs --size full   # save 1M test recommendations
    python -m notebooks.svd_experiments extra-plots        # length, popularity, kNN gain
    python -m notebooks.svd_experiments synthetic-elbow    # elbow on 6 clean themes

tune  -> results/svd_tune.csv   (validation split only, this is where k and the weighting get picked)
scale -> results/svd_scale.csv  (test split, scored once at 10k, 100k, full with the picked settings)
power -> results/svd_power.csv  (same settings, power method vs scipy, for the timing comparison)
knn-tune -> results/svd_knn_tune.csv (validation split; fits once per k, then scores plain SVD
            and every number of neighbors on that same fit, so it runs in one process and
            has no memory column. Measure memory with single runner runs instead.)
final -> results/svd_final_test.csv (test split, scored once per config and size, accuracy
         only. Time and memory for the report come from notebooks/final_benchmark.py.)

Every time and memory number these stages write is from a dev machine: dev only, not for
the report.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.metrics import assert_valid_recommendations, bootstrap_ci, per_playlist_metrics, summarize
from src.run_experiment import append_result_row, frac_short_lists, prepare_run
from src.split import SEED
from src.svd_rec import TruncatedSVDRecommender, power_method_svd

VAL = "data/processed/split_val.npz"
TEST = "data/processed/split.npz"
RESULTS = Path("results")
FIGURES = Path("figures")

# "idf+rescale" means idf weights for the SVD, then scores divided back by the weights.
WEIGHTINGS = {"none": [], "idf": ["--svd-weighting", "idf"],
              "idf+rescale": ["--svd-weighting", "idf", "--svd-rescale"]}


def run(size, rank, weighting, method, split, out_csv, ncv=None, dtype="float64"):
    """One run of the shared runner in a new process, with memory measured."""
    cmd = [sys.executable, "-m", "src.run_experiment", "--method", "svd", "--size", size,
           "--rank", str(rank), "--svd-method", method, "--split-path", split,
           "--results-csv", str(out_csv), "--measure-memory", *WEIGHTINGS[weighting]]
    if ncv is not None and method == "scipy":
        cmd += ["--svd-ncv", str(ncv)]
    if dtype != "float64":
        cmd += ["--svd-dtype", dtype]
    print(" ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)


# The two configs picked on the validation split (docs/svd_results.md).
FINAL = {
    "svd": ["--rank", "256", "--svd-method", "scipy", "--svd-weighting", "idf",
            "--svd-ncv", "320", "--svd-dtype", "float32"],
    "svd_knn": ["--rank", "64", "--svd-method", "scipy", "--svd-weighting", "idf",
                "--svd-dtype", "float32", "--svd-neighbors", "200"],
}


def final_command(method, size, out_csv=RESULTS / "svd_final_test.csv", save_recs=None):
    """argv for one accuracy-only test-split run of a final config, in a new process."""
    cmd = [sys.executable, "-m", "src.run_experiment", "--method", method, "--size", size,
           "--split-path", TEST, "--results-csv", str(out_csv), *FINAL[method]]
    if save_recs is not None:
        cmd += ["--save-recs", str(save_recs)]
    return cmd


def recs_path(method, size):
    """Where the saved test-split recommendations of a final config live (gitignored)."""
    return RESULTS / "recs" / f"{method}_{size}_test.npy"


def recs(args):
    # Same runs as `final`, but the rows go to a check file so the final table has no
    # duplicates. Their recall must equal the rows in svd_final_test.csv.
    for method in FINAL:
        cmd = final_command(method, args.size, RESULTS / "svd_recs_check.csv",
                            save_recs=recs_path(method, args.size))
        print(" ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True)


def final(args):
    for size in args.sizes:
        for method in args.methods:
            cmd = final_command(method, size)
            print(" ".join(cmd[1:]), flush=True)
            subprocess.run(cmd, check=True)


def tune(args):
    for weighting in args.weightings:
        for rank in args.ranks:
            run(args.size, rank, weighting, "scipy", VAL, RESULTS / "svd_tune.csv", args.ncv, args.dtype)


def scale(args):
    # Accuracy is the same every repeat; the repeats are only there to take the median time.
    for size in args.sizes:
        for _ in range(args.repeats):
            run(size, args.rank, args.weighting, "scipy", TEST, RESULTS / "svd_scale.csv", args.ncv, args.dtype)


def power(args):
    # Validation split, since this is about time and memory, not the final accuracy.
    for size in args.sizes:
        for method in ("power", "scipy"):
            run(size, args.rank, args.weighting, method, VAL, RESULTS / "svd_power.csv", args.ncv, args.dtype)


def frac_low_overlap(recs_a, recs_b, pad=-1):
    """Share of queries whose two top-k lists have less than half of k songs in common.

    Shared songs are counted out of k (padding never counts), so a short list that is
    all inside the other list can still count as low overlap.
    """
    k = recs_a.shape[1]
    shared = [len(np.intersect1d(a[a != pad], b[b != pad])) for a, b in zip(recs_a, recs_b)]
    return float(np.mean(np.array(shared) < k / 2))


def paired_recall_diff(recs_a, recs_b, hidden):
    """Per-query recall of a minus b, bootstrapped over the queries (a paired comparison).

    Both lists are scored on the same queries, so taking the difference query by query
    removes how hard each query is, which the two separate CIs can't do. If the 95% CI
    excludes 0, a really is better (or worse) than b on this kind of query.
    Returns a dict with the mean difference, its CI, and how many queries a wins and loses.
    """
    diff = (per_playlist_metrics(recs_a, hidden)["recall"]
            - per_playlist_metrics(recs_b, hidden)["recall"])
    mean, low, high = bootstrap_ci(diff)
    return {"recall_diff_mean": mean, "recall_diff_ci_low": low, "recall_diff_ci_high": high,
            "n_better": int((diff > 0).sum()), "n_worse": int((diff < 0).sum())}


def knn_rows(X_train, queries, hidden, rank, neighbors, k=500, ncv=None, dtype="float32"):
    """Fit idf SVD once at this rank, then score plain SVD and kNN for every m in neighbors.

    Plain SVD and every m share one fit, so the only thing that changes between rows is
    how the songs get scored. neighbors = 0 in a row means plain SVD.
    """
    model = TruncatedSVDRecommender(rank=rank, method="scipy", weighting="idf", ncv=ncv,
                                    dtype=dtype, neighbors=max(neighbors))  # so fit embeds
    t0 = time.perf_counter()
    model.fit(X_train)
    fit_time = time.perf_counter() - t0
    rows = []
    plain = None
    for m in [None, *neighbors]:
        model.neighbors = m
        t0 = time.perf_counter()
        recs = model.recommend(queries, k=k)
        query_time = (time.perf_counter() - t0) / queries.shape[0]
        assert_valid_recommendations(recs, queries, k=k)
        if plain is None:
            plain = recs  # the first pass is plain SVD; kNN lists get compared with it
        rows.append({"rank": rank, "neighbors": m or 0, "fit_time_s": fit_time,
                     "mean_query_time_s": query_time, "frac_short_lists": frac_short_lists(recs),
                     "frac_low_overlap_with_plain": frac_low_overlap(recs, plain),
                     **paired_recall_diff(recs, plain, hidden),  # all zeros for plain itself
                     **summarize(recs, hidden)})
        print(f"k={rank} m={m or 'plain'} recall={rows[-1]['recall_mean']:.4f} "
              f"short={rows[-1]['frac_short_lists']:.3f} "
              f"low_overlap={rows[-1]['frac_low_overlap_with_plain']:.3f} "
              f"diff={rows[-1]['recall_diff_mean']:+.4f} "
              f"({rows[-1]['recall_diff_ci_low']:+.4f}, {rows[-1]['recall_diff_ci_high']:+.4f}) query={query_time * 1000:.1f} ms",
              flush=True)
    return rows


def knn_tune(args):
    prep = prepare_run(args.size, VAL, Path("data/processed"))  # same steps as every run
    for rank in args.ranks:
        for row in knn_rows(prep.X_train, prep.queries, prep.split.hidden, rank, args.neighbors,
                            ncv=args.ncv, dtype=args.dtype):
            append_result_row(RESULTS / "svd_knn_tune.csv", {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(), "size": args.size,
                "split": Path(VAL).name, "dtype": args.dtype, "ncv": args.ncv or "", **row})


def load(name):
    """Read a results CSV and split the params column into its own columns."""
    df = pd.read_csv(RESULTS / name)
    params = df["params"].map(json.loads)
    df["rank"] = params.map(lambda p: p["rank"])
    df["svd_method"] = params.map(lambda p: p["method"])
    df["weighting"] = params.map(lambda p: "none" if p.get("weighting", "none") == "none"
                                 else "idf+rescale" if p.get("rescale") else "idf")
    return df


def poster_style():
    """Big text and thick lines, so the figures still read on a 3 x 2 ft poster."""
    plt.rcParams.update({"font.size": 16, "axes.labelsize": 18, "axes.titlesize": 18,
                         "legend.fontsize": 14, "xtick.labelsize": 15, "ytick.labelsize": 15,
                         "lines.linewidth": 2.5, "lines.markersize": 9})


def recall_errorbars(ax, x, d, **style):
    """One line of Recall@500 against x, with the 95% bootstrap CI as error bars."""
    err = [d["recall_mean"] - d["recall_ci_low"], d["recall_ci_high"] - d["recall_mean"]]
    ax.errorbar(x, d["recall_mean"], yerr=err, capsize=4, **style)


# How each SVD variant looks in every figure. kNN uses its color from plot_style.py.
VARIANT_STYLE = {
    "none": dict(color="#D55E00", linestyle=":", marker="s", label="SVD, no weighting"),
    "idf+rescale": dict(color="#D55E00", linestyle="--", marker="^", label="SVD, idf + rescale"),
    "idf": dict(color="#D55E00", linestyle="-", marker="v", label="SVD, idf"),
    "knn": dict(color="#CC79A7", linestyle="-", marker="<", label="SVD idf + kNN (200 neighbors)"),
}


def plot_recall_vs_k(tune_df, knn_df, size, path):
    """Validation Recall@500 against k for each weighting, plus the kNN variant if it was run
    at this size. Returns the figure's path."""
    fig, ax = plt.subplots(figsize=(9, 6))
    for weighting in ["none", "idf+rescale", "idf"]:
        d = tune_df[(tune_df["size"] == size) & (tune_df["weighting"] == weighting)]
        if len(d):
            d = d.sort_values("rank")
            recall_errorbars(ax, d["rank"], d, **VARIANT_STYLE[weighting])
    d = knn_df[(knn_df["size"] == size) & (knn_df["neighbors"] == 200)] if knn_df is not None else []
    if len(d):
        d = d.sort_values("rank")
        recall_errorbars(ax, d["rank"], d, **VARIANT_STYLE["knn"])
    n = {"10k": "10,000", "100k": "100,000", "full": "1,000,000"}[size]
    ax.set_xscale("log", base=2)
    ks = sorted(tune_df.loc[tune_df["size"] == size, "rank"].unique())
    ax.set_xticks(ks, [str(k) for k in ks])  # 16, 32, ... reads better than 2^4, 2^5
    ax.minorticks_off()
    ax.set_xlabel("number of SVD dimensions k (log scale)")
    ax.set_ylabel("Recall@500 (validation, 95% CI)")
    ax.set_title(f"Truncated SVD: recall vs k ({n} playlists)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def length_bins(lengths, n_bins=4):
    """Put every playlist in one of n_bins length groups with about the same number of
    playlists each (quantiles), labeled like "10-24 songs"."""
    groups = pd.qcut(lengths, n_bins, duplicates="drop")
    labels = {g: f"{int(np.floor(g.left)) + 1}-{int(g.right)} songs" for g in groups.categories}
    return np.array([labels[g] for g in groups]), list(labels.values())


def recall_by_group(recs, hidden, groups, order):
    """Mean Recall@500 and its 95% bootstrap CI within each group of test playlists."""
    recall = per_playlist_metrics(recs, hidden)["recall"]
    rows = []
    for g in order:
        mean, low, high = bootstrap_ci(recall[groups == g])
        rows.append({"group": g, "n": int((groups == g).sum()), "recall_mean": mean,
                     "recall_ci_low": low, "recall_ci_high": high})
    return pd.DataFrame(rows)


# Popularity = how many training playlists have the song. Buckets go up by 10x.
POP_EDGES = [0, 10, 100, 1_000, 10_000, np.inf]
POP_LABELS = ["0-9", "10-99", "100-999", "1,000-9,999", "10,000+"]


def popularity_shares(songs, counts):
    """Share of the given songs (padding -1 left out) that falls in each popularity bucket."""
    songs = songs[songs >= 0]
    which = np.digitize(counts[songs], POP_EDGES[1:-1])  # bucket 0 .. 4
    return np.bincount(which, minlength=len(POP_LABELS)) / len(songs)


def plot_grouped_bars(ax, groups, series, colors):
    """Side-by-side bars: one cluster per group, one bar per series, optional CI error bars."""
    width = 0.8 / len(series)
    for i, (name, d) in enumerate(series.items()):
        x = np.arange(len(groups)) + (i - (len(series) - 1) / 2) * width
        err = None
        if "recall_ci_low" in d:
            err = [d["recall_mean"] - d["recall_ci_low"], d["recall_ci_high"] - d["recall_mean"]]
        ax.bar(x, d["recall_mean"] if "recall_mean" in d else d["share"], width, yerr=err,
               capsize=4, color=colors[name], label=name, edgecolor="black", linewidth=0.5)
    ax.set_xticks(np.arange(len(groups)), groups)


def plot_recall_by_length(tables, path):
    """Figure: test Recall@500 by playlist length, one bar per method, 95% CIs."""
    fig, ax = plt.subplots(figsize=(10, 6))
    order = list(next(iter(tables.values()))["group"])
    plot_grouped_bars(ax, order, tables, LENGTH_COLORS)
    ax.set_xlabel("playlist length (songs, before hiding 20%)")
    ax.set_ylabel("Recall@500 (test, 95% CI)")
    ax.set_title("Truncated SVD: recall by playlist length (1,000,000 playlists)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_popularity(shares, path):
    """Figure: how popular the held-out songs and the recommended songs are."""
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_grouped_bars(ax, POP_LABELS, {k: {"share": v} for k, v in shares.items()}, POP_COLORS)
    ax.set_xlabel("song popularity (number of training playlists with the song)")
    ax.set_ylabel("share of songs")
    ax.set_title("Popularity of held-out vs recommended songs (1,000,000 playlists)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_knn_gain(knn_df, path, size="100k", neighbors=200):
    """Figure: kNN minus plain SVD recall at the same k (paired bootstrap 95% CI)."""
    d = knn_df[(knn_df["size"] == size) & (knn_df["neighbors"] == neighbors)].sort_values("rank")
    fig, ax = plt.subplots(figsize=(9, 6))
    err = [d["recall_diff_mean"] - d["recall_diff_ci_low"],
           d["recall_diff_ci_high"] - d["recall_diff_mean"]]
    ax.axhline(0, color="black", linewidth=1.5)
    ax.errorbar(d["rank"], d["recall_diff_mean"], yerr=err, capsize=5,
                **{k: v for k, v in VARIANT_STYLE["knn"].items() if k != "label"})
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(d["rank"]), [str(k) for k in d["rank"]])
    ax.minorticks_off()
    ax.set_xlabel("number of SVD dimensions k (log scale)")
    ax.set_ylabel("Recall@500: kNN minus plain SVD")
    n = {"10k": "10,000", "100k": "100,000", "full": "1,000,000"}[size]
    ax.set_title(f"Gain from kNN ({neighbors} neighbors) over plain SVD, same k\n"
                 f"(validation, {n} playlists, paired 95% CI)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


LENGTH_COLORS = {"SVD, idf, k = 256": "#D55E00", "SVD + kNN, k = 64": "#CC79A7"}
POP_COLORS = {"held-out songs (truth)": "#999999", **LENGTH_COLORS}


def extra_plots(args):
    """Recall by playlist length and popularity of the recommendations (test split, 1M),
    and the kNN gain over plain SVD (validation, 100k). Accuracy and recommendations only."""
    FIGURES.mkdir(exist_ok=True)
    poster_style()
    prep = prepare_run("full", TEST, Path("data/processed"))
    hidden = prep.split.hidden
    names = {"svd": "SVD, idf, k = 256", "svd_knn": "SVD + kNN, k = 64"}
    all_recs = {names[m]: np.load(recs_path(m, "full")) for m in FINAL}

    # Length of the whole playlist before hiding, from the raw matrix (same rows at every size).
    X = sp.load_npz(Path("data/processed") / "playlists_10k.npz").tocsr()
    lengths = np.diff(X.indptr)[prep.split.test_rows]
    groups, order = length_bins(lengths)
    tables = {name: recall_by_group(r, hidden, groups, order) for name, r in all_recs.items()}
    for name, t in tables.items():
        print(name)
        print(t.to_string(index=False))
    print(plot_recall_by_length(tables, FIGURES / "svd_recall_by_length_1m.png"))

    counts = np.bincount(prep.X_train.indices, minlength=prep.X_train.shape[1])
    shares = {"held-out songs (truth)": popularity_shares(np.concatenate(hidden), counts)}
    shares.update({name: popularity_shares(r.ravel(), counts) for name, r in all_recs.items()})
    for name, sh in shares.items():
        songs = np.concatenate(hidden) if name.startswith("held") else all_recs[name].ravel()
        songs = songs[songs >= 0]
        print(f"{name}: median popularity {np.median(counts[songs]):.0f}, shares "
              + ", ".join(f"{l} {v:.3f}" for l, v in zip(POP_LABELS, sh)))
    print(plot_popularity(shares, FIGURES / "svd_popularity_1m.png"))

    print(plot_knn_gain(pd.read_csv(RESULTS / "svd_knn_tune.csv"), FIGURES / "svd_knn_gain_vs_k.png"))


def elbow_curve(A, max_k):
    """Share of ||A||_F^2 the top k directions keep, for k = 1 .. max_k (M4D 7.2).

    ||A - A_k||_F^2 is the sum of the left-out sigma_j^2, so the top k keep the sum of the
    first k sigma_j^2. A is 0/1, so ||A||_F^2 is just the number of nonzeros.
    """
    s, _ = power_method_svd(A, max_k)
    return np.cumsum(s ** 2) / A.nnz


def mixed_theme_playlists(pop_frac, n=6000, n_themes=6, per_theme=400, n_extra=3000,
                          length=30, seed=SEED):
    """Synthetic 0/1 playlists: 6 themes of 400 songs each plus 3000 songs in no theme.

    Each playlist picks one theme. round(pop_frac * length) of its songs are drawn from all
    songs by Zipf popularity (p ~ 1 / rank, ranks shuffled once), the rest from its theme.
    A song drawn twice counts once (sets), so a few playlists end up slightly shorter.
    """
    rng = np.random.default_rng(seed)
    n_songs = n_themes * per_theme + n_extra
    rank = rng.permutation(n_songs) + 1  # song j has popularity rank rank[j]
    p_pop = (1 / rank) / (1 / rank).sum()
    n_pop = int(round(pop_frac * length))
    rows, cols = [], []
    for i in range(n):
        theme = rng.integers(n_themes)
        songs = theme * per_theme + rng.choice(per_theme, length - n_pop, replace=False)
        if n_pop:
            songs = np.concatenate([songs, rng.choice(n_songs, n_pop, replace=False, p=p_pop)])
        songs = np.unique(songs)
        rows += [i] * len(songs)
        cols += songs.tolist()
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n_songs))


def dimension_gains(A, max_k):
    """Share of ||A||_F^2 each extra dimension adds: sigma_k^2 / ||A||_F^2, k = 1 .. max_k."""
    return np.diff(elbow_curve(A, max_k), prepend=0)


SYNTH_LINES = {0.0: dict(color="#0072B2", marker="o", label="clean themes (0% popular songs)"),
               0.3: dict(color="#D55E00", marker="s", label="30% popular songs mixed in")}


def plot_synthetic_elbow(path, max_k=15, pop_fracs=(0.0, 0.3)):
    """Two elbow lines on one figure: the same 6 themes with and without popular songs."""
    gains = {f: dimension_gains(mixed_theme_playlists(f), max_k) for f in pop_fracs}
    fig, ax = plt.subplots(figsize=(10, 6))
    for f, g in gains.items():
        ax.plot(np.arange(1, max_k + 1), g, **SYNTH_LINES[f])
    ax.axvline(6, color="black", linestyle="--", linewidth=1.5, label="6 themes (truth)")
    ax.set_xticks(range(1, max_k + 1))
    ax.set_xlabel("SVD dimension k")
    ax.set_ylabel(r"share of $\|A\|_F^2$ added by dimension k")
    ax.set_title("Synthetic playlists with 6 themes: the elbow appears and disappears")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path, gains


def synthetic_elbow(args):
    FIGURES.mkdir(exist_ok=True)
    poster_style()
    path, gains = plot_synthetic_elbow(FIGURES / "svd_elbow_synthetic.png")
    for f, g in gains.items():
        print(f"pop_frac={f}: gains k=1..8 " + " ".join(f"{x:.4f}" for x in g[:8])
              + f"  gain(6)/gain(7) = {g[5] / g[6]:.2f}")
    print(path)


def plot(args):
    """Recall figures only. Time and memory figures come from notebooks/final_benchmark.py."""
    FIGURES.mkdir(exist_ok=True)
    poster_style()
    tune_df = load("svd_tune.csv").drop_duplicates(["size", "rank", "weighting"], keep="last")
    knn_df = pd.read_csv(RESULTS / "svd_knn_tune.csv")
    for size in tune_df["size"].unique():
        print(plot_recall_vs_k(tune_df, knn_df, size, FIGURES / f"svd_recall_vs_k_{size}.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("tune")
    p.add_argument("--size", default="100k", choices=["10k", "100k", "full"])
    p.add_argument("--ranks", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    p.add_argument("--weightings", nargs="+", default=list(WEIGHTINGS), choices=list(WEIGHTINGS))
    p.add_argument("--ncv", type=int, default=None, help="ARPACK working vectors (memory)")
    p.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    p.set_defaults(fn=tune)

    for name, fn, sizes in [("scale", scale, ["10k", "100k", "full"]),
                            ("power", power, ["10k", "100k"])]:
        p = sub.add_parser(name)
        p.add_argument("--rank", type=int, default=128)
        p.add_argument("--weighting", default="none", choices=list(WEIGHTINGS))
        p.add_argument("--sizes", nargs="+", default=sizes, choices=["10k", "100k", "full"])
        p.add_argument("--repeats", type=int, default=3)
        p.add_argument("--ncv", type=int, default=None, help="ARPACK working vectors (memory)")
        p.add_argument("--dtype", default="float64", choices=["float64", "float32"])
        p.set_defaults(fn=fn)

    p = sub.add_parser("knn-tune")
    p.add_argument("--size", default="100k", choices=["10k", "100k", "full"])
    p.add_argument("--ranks", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--neighbors", type=int, nargs="+", default=[50, 100, 200, 500, 1000])
    p.add_argument("--ncv", type=int, default=None, help="ARPACK working vectors (memory)")
    p.add_argument("--dtype", default="float32", choices=["float64", "float32"])
    p.set_defaults(fn=knn_tune)

    p = sub.add_parser("final")
    p.add_argument("--sizes", nargs="+", default=["10k", "100k"], choices=["10k", "100k", "full"])
    p.add_argument("--methods", nargs="+", default=list(FINAL), choices=list(FINAL))
    p.set_defaults(fn=final)

    p = sub.add_parser("recs")
    p.add_argument("--size", default="full", choices=["10k", "100k", "full"])
    p.set_defaults(fn=recs)
    sub.add_parser("extra-plots").set_defaults(fn=extra_plots)
    sub.add_parser("synthetic-elbow").set_defaults(fn=synthetic_elbow)

    sub.add_parser("plot").set_defaults(fn=plot)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
