"""One timing run for every method on one machine (docs/minhash_plan.md, task M5).

Run from the repo root, on one machine only (so every time and memory number is comparable).
The final run was on Mueez's Apple M5 Mac (10 cores, 16 GB RAM):

    python -m notebooks.final_benchmark run        # about 1.5 to 2 hours, start it in the background
    python -m notebooks.final_benchmark summary

run     -> results/final_benchmark.csv  (test split, --measure-memory, a fresh process per run,
                                         3 repeats per method and size; resumable)
summary -> results/final_table.csv and results/final_table.md

`run` skips (method, size, repeat) runs that are already in the CSV, so you can stop it and
start it again. If you change a method's config below, delete that method's rows first, or
the old rows will be counted as done.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

TEST = "data/processed/split.npz"
RESULTS = Path("results")
BENCH_CSV = RESULTS / "final_benchmark.csv"
TABLE_CSV = RESULTS / "final_table.csv"
TABLE_MD = RESULTS / "final_table.md"
BEST_JSON = RESULTS / "minhash_best.json"
KNN_BEST_JSON = RESULTS / "exact_knn_best.json"

SIZES = ["10k", "100k", "full"]
REPEATS = 3
# Same order every repeat (plan: "same order of methods every repeat").
METHOD_ORDER = ["random", "popularity", "minhash_lsh", "exact_knn", "frequent_itemsets", "svd",
                "svd_knn"]


def minhash_flags(path=BEST_JSON):
    """Flags for the MinHash config picked on validation (M7 writes results/minhash_best.json)."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found. MinHash is picked in M7, run that first, or skip "
                         "MinHash with --methods.")
    c = json.loads(path.read_text())
    return ["--n-hashes", str(c["n_hashes"]), "--bands", str(c["bands"]),
            "--rows", str(c["rows"]), "--max-candidates", str(c["max_candidates"]),
            "--weight-power", str(c["weight_power"])]


def knn_flags(path=KNN_BEST_JSON):
    """Flags for the exact kNN config picked on validation (minhash_sanity knn-best)."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `python -m notebooks.minhash_sanity knn-best` "
                         "first, or skip exact_knn with --methods.")
    c = json.loads(path.read_text())
    return ["--n-neighbors", str(c["n_neighbors"]), "--weight-power", str(c["weight_power"])]


def final_configs(methods=None):
    """Extra runner flags for each method's final config. Edit the TODOs with the owners.

    methods: only build these (so a missing minhash_best.json does not block, say, an
    SVD-only run).
    """
    configs = {
        "random": [],
        "popularity": [],
        # Picked on the 1M validation split by the rule in docs/minhash_plan.md section 3.
        # Filled in below only if MinHash is wanted, since it reads results/minhash_best.json.
        "minhash_lsh": None,
        # Exact Jaccard kNN (M4), picked on validation by the same rule; read below.
        "exact_knn": None,
        # Mueez's final Frequent Itemsets configuration, selected on validation.
    "frequent_itemsets": [
    "--min-support", "10",
    "--min-confidence", "0.02",
    "--max-tracks", "5000",
],
        # Lochlan's final SVD, picked on validation (docs/svd_results.md): idf, k = 256,
        # scipy eigsh, ncv 320. float32 gives the same recall as float64 and half the memory.
        "svd": ["--rank", "256", "--svd-method", "scipy", "--svd-weighting", "idf",
                "--svd-ncv", "320", "--svd-dtype", "float32"],
        # Side result: kNN in SVD space (k = 64, 200 nearest playlists by cosine), picked on
        # validation. Its own entry so its time and memory come from this same benchmark.
        "svd_knn": ["--rank", "64", "--svd-method", "scipy", "--svd-weighting", "idf",
                    "--svd-dtype", "float32", "--svd-neighbors", "200"],
    }
    if methods is not None:
        configs = {m: f for m, f in configs.items() if m in methods}
    if "minhash_lsh" in configs:
        configs["minhash_lsh"] = minhash_flags()
    if "exact_knn" in configs:
        configs["exact_knn"] = knn_flags()
    return configs


def run_command(method, size, flags, out_csv=BENCH_CSV, save_recs=None):
    """argv for one fresh-process timed run on the test split."""
    cmd = [sys.executable, "-m", "src.run_experiment", "--method", method, "--size", size,
           "--split-path", TEST, "--results-csv", str(out_csv), "--measure-memory", *flags]
    if save_recs:
        cmd += ["--save-recs", str(save_recs)]
    return cmd


def runs_done(csv_path, method, size):
    """How many rows for (method, size) are already in the benchmark CSV."""
    csv_path = Path(csv_path)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return 0
    df = pd.read_csv(csv_path)
    return int(((df["method"] == method) & (df["size"] == size)).sum())


def plan_runs(configs, sizes, repeats, done_fn):
    """The (method, size, repeat) runs still to do, in order: size, then repeat, then method."""
    todo = []
    for size in sizes:
        for repeat in range(repeats):
            for method in METHOD_ORDER:
                if method in configs and repeat >= done_fn(method, size):
                    todo.append((method, size, repeat))
    return todo


def run(args):
    configs = final_configs(args.methods)
    todo = plan_runs(configs, args.sizes, args.repeats,
                     lambda m, s: runs_done(BENCH_CSV, m, s))
    print(f"{len(todo)} runs to do", flush=True)
    for i, (method, size, repeat) in enumerate(todo, 1):
        save = f"results/recs/final_{method}_{size}.npy" if repeat == 0 else None
        cmd = run_command(method, size, configs[method], save_recs=save)
        print(f"[{i}/{len(todo)}] {method} {size} repeat {repeat + 1}: " + " ".join(cmd[3:]),
              flush=True)
        subprocess.run(cmd, check=True)


def summarize_benchmark(df):
    """One row per (method, size): median, min and max of the cost columns over the repeats,
    plus the metrics with their CIs (identical across repeats, so the first row is used).
    """
    cost = ["fit_time_s", "mean_query_time_s", "peak_mem_mb", "index_size_mb"]
    cost = [c for c in cost if c in df.columns]
    rows = []
    for (method, size), g in df.groupby(["method", "size"], sort=False):
        out = {"method": method, "size": size, "repeats": len(g)}
        for c in cost:
            vals = pd.to_numeric(g[c], errors="coerce")
            out[c] = vals.median()
            out[c + "_min"] = vals.min()
            out[c + "_max"] = vals.max()
        for m in ["recall", "r_precision", "ndcg", "hit_rate"]:
            for suffix in ["mean", "ci_low", "ci_high"]:
                out[f"{m}_{suffix}"] = g[f"{m}_{suffix}"].iloc[0]
        rows.append(out)
    table = pd.DataFrame(rows)
    method_rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    size_rank = {s: i for i, s in enumerate(SIZES)}
    table = table.sort_values(["size", "method"], key=lambda col: col.map(
        size_rank if col.name == "size" else method_rank)).reset_index(drop=True)
    return table


def _fmt(x, digits=3):
    return "" if pd.isna(x) else f"{x:.{digits}f}"


def markdown_table(table):
    """The summary as a GitHub markdown table (no extra dependency)."""
    header = ["Method", "Size", "Fit (s)", "Query (ms/playlist)", "Peak mem added (MB)",
              "Index (MB)", "Recall@500 (95% CI)", "R-prec", "NDCG@500", "Hit rate"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in table.itertuples():
        lines.append("| " + " | ".join([
            r.method, r.size, _fmt(r.fit_time_s, 1), _fmt(r.mean_query_time_s * 1e3, 2),
            _fmt(r.peak_mem_mb, 0), _fmt(getattr(r, "index_size_mb", float("nan")), 1),
            f"{r.recall_mean:.3f} ({r.recall_ci_low:.3f}-{r.recall_ci_high:.3f})",
            _fmt(r.r_precision_mean), _fmt(r.ndcg_mean), _fmt(r.hit_rate_mean)]) + " |")
    return "\n".join(lines) + "\n"


def summary(args):
    table = summarize_benchmark(pd.read_csv(BENCH_CSV))
    table.to_csv(TABLE_CSV, index=False)
    TABLE_MD.write_text(markdown_table(table), encoding="utf-8")
    print(markdown_table(table))
    print(f"Wrote {TABLE_CSV} and {TABLE_MD}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("run")
    p.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    p.add_argument("--repeats", type=int, default=REPEATS)
    p.add_argument("--methods", nargs="+", default=None, choices=METHOD_ORDER,
                   help="run only these methods (default: every method with a final config)")
    p.set_defaults(fn=run)
    sub.add_parser("summary").set_defaults(fn=summary)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
