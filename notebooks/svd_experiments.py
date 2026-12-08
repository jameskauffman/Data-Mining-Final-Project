"""Every SVD run the final report needs, plus the plots.

Each run is its own `python -m src.run_experiment` call, so it gets a fresh process and
the memory number only counts that run.

Run from the repo root, in this order:

    python -m notebooks.svd_experiments tune               # 100k, validation split
    python -m notebooks.svd_experiments tune --size full --ranks 128 256 --weightings <best>
    python -m notebooks.svd_experiments scale --rank <best k> --weighting <best>
    python -m notebooks.svd_experiments power              # power method vs scipy timing
    python -m notebooks.svd_experiments plot

tune  -> results/svd_tune.csv   (validation split only, this is where k and the weighting get picked)
scale -> results/svd_scale.csv  (test split, scored once at 10k, 100k, full with the picked settings)
power -> results/svd_power.csv  (same settings, power method vs scipy, for the timing comparison)
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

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


def load(name):
    """Read a results CSV and split the params column into its own columns."""
    df = pd.read_csv(RESULTS / name)
    params = df["params"].map(json.loads)
    df["rank"] = params.map(lambda p: p["rank"])
    df["svd_method"] = params.map(lambda p: p["method"])
    df["weighting"] = params.map(lambda p: "none" if p.get("weighting", "none") == "none"
                                 else "idf+rescale" if p.get("rescale") else "idf")
    return df


def plot(args):
    FIGURES.mkdir(exist_ok=True)
    sizes = ["10k", "100k", "full"]

    # 1. Recall vs k for each weighting, with the 95 percent CI as error bars.
    tune_df = load("svd_tune.csv").drop_duplicates(["size", "rank", "weighting"], keep="last")
    for size, df in tune_df.groupby("size"):
        plt.figure(figsize=(6, 4))
        for weighting, d in df.sort_values("rank").groupby("weighting"):
            err = [d["recall_mean"] - d["recall_ci_low"], d["recall_ci_high"] - d["recall_mean"]]
            plt.errorbar(d["rank"], d["recall_mean"], yerr=err, marker="o", capsize=3,
                         label=weighting)
        plt.xscale("log", base=2)
        plt.xlabel("rank k")
        plt.ylabel("Recall@500 (validation)")
        plt.title(f"SVD recall vs k, {size} playlists")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIGURES / f"svd_recall_vs_k_{size}.png", dpi=150)
        print(df.sort_values(["weighting", "rank"])[
            ["weighting", "rank", "recall_mean", "recall_ci_low", "recall_ci_high",
             "ndcg_mean", "fit_time_s", "peak_mem_mb"]].to_string(index=False))

    # 2. Fit time, query time, and memory as the data grows (median of the repeats).
    scale_df = load("svd_scale.csv")
    med = scale_df.groupby("size")[["fit_time_s", "mean_query_time_s", "peak_mem_mb",
                                    "recall_mean", "recall_ci_low", "recall_ci_high",
                                    "ndcg_mean", "n_tracks_kept"]].median()
    med = med.reindex([s for s in sizes if s in med.index])
    print(med.to_string())
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, col, label in zip(axes, ["fit_time_s", "mean_query_time_s", "peak_mem_mb"],
                              ["fit time (s)", "query time per playlist (s)", "peak memory (MB)"]):
        ax.plot(med.index, med[col], marker="o")
        ax.set_ylabel(label)
        ax.set_xlabel("playlists")
        ax.grid(alpha=0.3)
    fig.suptitle("Truncated SVD cost as the data grows (scipy, test split)")
    fig.tight_layout()
    fig.savefig(FIGURES / "svd_cost_vs_size.png", dpi=150)

    # 3. Power method vs scipy fit time at each size.
    power_df = load("svd_power.csv")
    plt.figure(figsize=(5, 4))
    for method, d in power_df.groupby("svd_method"):
        d = d.set_index("size").reindex([s for s in sizes if s in set(d["size"])])
        plt.plot(d.index, d["fit_time_s"], marker="o", label=method)
    plt.yscale("log")
    plt.xlabel("playlists")
    plt.ylabel("fit time (s, log scale)")
    plt.title("Power method vs scipy eigsh (ARPACK), k = 256")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES / "svd_power_vs_scipy.png", dpi=150)
    print(power_df[["size", "svd_method", "rank", "fit_time_s", "peak_mem_mb",
                    "recall_mean"]].to_string(index=False))
    print(f"Saved plots to {FIGURES}/")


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

    sub.add_parser("plot").set_defaults(fn=plot)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
