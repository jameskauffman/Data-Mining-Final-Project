"""Ethics figure: share of hidden songs each method gets back, by how popular the song is.

    python -m notebooks.ethics_popularity                # 1M playlists, MinHash, itemsets, SVD
    python -m notebooks.ethics_popularity --size 100k

Reads the test-split recommendations saved by the final benchmark
(results/recs/final_<method>_<size>.npy, repeat 0). For SVD it falls back to
results/recs/svd_<size>_test.npy (svd_experiments recs). Writes
figures/ethics_popularity_<size>.png and prints the numbers behind it.

Popularity = number of training playlists with the song, counted on the training matrix of
the run after the rare-song filter (hidden songs removed), never from tracks.parquet.
Hidden songs in fewer than 5 training playlists are filtered out, so no method can recommend
them; they are left out of the bars and their share is printed (put it in the caption).
Accuracy only, no timing.
"""

import argparse
from pathlib import Path

import numpy as np

from src.metrics import assert_valid_recommendations
from src.run_experiment import prepare_run
from src.split import MIN_TRACK_COUNT

TEST = "data/processed/split.npz"
PROCESSED = Path("data/processed")
RECS = Path("results/recs")
FIGURES = Path("figures")

# Popularity buckets (training playlists with the song). Below 5 is the rare-song filter.
POP_EDGES = [5, 100, 1_000, 10_000, np.inf]
POP_LABELS = ["5-99", "100-999", "1,000-9,999", "10,000+"]

METHODS = ["minhash_lsh", "frequent_itemsets", "svd"]
LABELS = {"minhash_lsh": "MinHash/LSH", "frequent_itemsets": "Frequent itemsets",
          "svd": "Truncated SVD"}
# Okabe-Ito blue, green, orange: easy to tell apart, also for color-blind readers.
COLORS = {"minhash_lsh": "#0072B2", "frequent_itemsets": "#009E73", "svd": "#D55E00"}
SIZE_NAME = {"10k": "10,000", "100k": "100,000", "full": "1,000,000"}


def recovered_by_popularity(recs, hidden, pop, edges=POP_EDGES):
    """Share of hidden songs found in the recommendations, per popularity bucket.

    recs: (n_queries, k) int array, -1 is padding. hidden: list of int arrays, one per query.
    pop: training playlist count of every song. Returns (share, n_hidden) per bucket, plus
    the share of all hidden songs that fall below edges[0] (filtered, never recoverable).
    """
    n_buckets = len(edges) - 1
    found = np.zeros(n_buckets)
    total = np.zeros(n_buckets)
    below, n_all = 0, 0
    for row, h in zip(recs, hidden):
        h = np.asarray(h)
        n_all += len(h)
        p = pop[h]
        below += int((p < edges[0]).sum())
        keep = p >= edges[0]
        h, p = h[keep], p[keep]
        bucket = np.digitize(p, edges[1:-1])  # 0 .. n_buckets - 1
        hit = np.isin(h, row[row >= 0])
        total += np.bincount(bucket, minlength=n_buckets)
        found += np.bincount(bucket, weights=hit, minlength=n_buckets)
    share = np.divide(found, total, out=np.full(n_buckets, np.nan), where=total > 0)
    return share, total.astype(int), below / max(n_all, 1)


def find_recs(size, methods, recs_dir=RECS):
    """{method: path} of saved test recommendations; skips methods with no file."""
    found = {}
    for m in methods:
        for path in [recs_dir / f"final_{m}_{size}.npy", recs_dir / f"{m}_{size}_test.npy"]:
            if path.exists():
                found[m] = path
                break
    return found


def plot(shares, counts, below, size, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    methods = [m for m in METHODS if m in shares]
    width = 0.8 / len(methods)
    x = np.arange(len(POP_LABELS))
    for i, m in enumerate(methods):
        xi = x + (i - (len(methods) - 1) / 2) * width
        bars = ax.bar(xi, shares[m], width, color=COLORS[m], label=LABELS[m])
        for b, v in zip(bars, shares[m]):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center",
                        va="bottom", fontsize=9)
    ax.set_xticks(x, [f"{lab}\n(n = {n:,})" for lab, n in zip(POP_LABELS, counts)])
    ax.set_xlabel("song popularity (training playlists with the song)")
    ax.set_ylabel("share of hidden songs recovered")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", default="full", choices=list(SIZE_NAME))
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    args = parser.parse_args()

    paths = find_recs(args.size, args.methods)
    missing = [m for m in args.methods if m not in paths]
    if missing:
        print(f"no saved recommendations for {missing} at {args.size} in {RECS}/, left out")
    if not paths:
        raise SystemExit("nothing to plot")

    prep = prepare_run(args.size, TEST, PROCESSED, MIN_TRACK_COUNT)
    pop = np.asarray(prep.X_train.sum(axis=0)).ravel()
    shares, counts, below = {}, None, None
    for m, path in paths.items():
        recs = np.load(path)
        assert_valid_recommendations(recs, prep.queries, k=recs.shape[1])
        shares[m], counts, below = recovered_by_popularity(recs, prep.split.hidden, pop)
        print(f"{LABELS[m]:18s} " + "  ".join(f"{lab}: {s:.3f}"
                                              for lab, s in zip(POP_LABELS, shares[m])))
    print("hidden songs per bucket: " + ", ".join(f"{lab} {n:,}"
                                                  for lab, n in zip(POP_LABELS, counts)))
    print(f"below the 5-playlist filter: {below:.1%}")

    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / f"ethics_popularity_{args.size}.png"
    plot(shares, counts, below, args.size, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
