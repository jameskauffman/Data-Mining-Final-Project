"""CLI runner for one recommender experiment (plan.md task T5).

Pipeline for one run:
    load matrix -> build_train (hide tracks) -> assert_no_leakage
    -> filter_rare_tracks (counts from training data only) -> build_queries
    -> fit -> recommend -> assert_valid_recommendations -> summarize
    -> append one row to results/runs.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import scipy.sparse as sp

from .baselines import make_recommender
from .frequent_itemsets import FrequentItemsetsRecommender
from .metrics import assert_valid_recommendations, summarize
from .minhash_lsh import MinHashLSHFastRecommender
from .split import (
    MIN_TRACK_COUNT, SEED, assert_no_leakage, build_queries, build_train,
    filter_rare_tracks, load_split,
)
from .svd_rec import TruncatedSVDRecommender

METHODS = ("popularity", "random", "minhash_lsh", "frequent_itemsets", "svd")


def matrix_path_for_size(processed_dir: Path, size: str) -> Path:
    """Return the matrix file path for a size label."""
    names = {
        "10k": "playlists_10k.npz",
        "100k": "playlists_100k.npz",
        "full": "playlists.npz",
    }
    try:
        return processed_dir / names[size]
    except KeyError as exc:
        raise ValueError(f"unknown size: {size}") from exc


def check_split_fits(split, n_rows: int):
    """Raise if any split row is outside a matrix with n_rows rows.

    Every size must be scored on the same test playlists (plan.md section 2), so a
    split that does not fit is an error, never something to trim silently.
    """
    outside = split.test_rows[split.test_rows >= n_rows]
    if outside.size:
        raise ValueError(f"{outside.size} split rows are outside this {n_rows}-row matrix; "
                         "rebuild the split from the first 10k rows")


def build_method(method: str, params: dict, seed=SEED):
    """Build one configured recommender. params holds method-specific knobs."""
    if method in ("popularity", "random"):
        return make_recommender(method, seed=seed)
    if method == "minhash_lsh":
        return MinHashLSHFastRecommender(seed=seed, **params)
    if method == "frequent_itemsets":
        return FrequentItemsetsRecommender(**params)
    if method == "svd":
        return TruncatedSVDRecommender(seed=seed, **params)
    raise ValueError(f"unknown method: {method}")


def append_result_row(csv_path: Path, row: dict):
    """Append one result row to a CSV, creating it (with a header) if needed.

    Raises if the file already has different columns, since appending anyway would
    put values under the wrong headings.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            existing = next(csv.reader(f), None)
        if existing is not None and existing != fieldnames:
            raise ValueError(f"{csv_path} has different columns; write to a new results file")
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def peak_rss_added_mb(fn, every_s=0.01):
    """Run fn() and return (its result, the most memory it added on top of what the
    process already used, in MB).

    A background thread reads the process's resident memory (RSS) every 10 ms and keeps
    the highest value. Loading the data happens before this, so it isn't counted.
    """
    proc = psutil.Process()
    base = peak = proc.memory_info().rss
    stop = threading.Event()

    def watch():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, proc.memory_info().rss)
            stop.wait(every_s)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        result = fn()
    finally:
        stop.set()
        watcher.join()
    peak = max(peak, proc.memory_info().rss)
    return result, (peak - base) / 2**20


def run_once(method: str, size: str, k: int, processed_dir: Path, split_path: Path,
             seed=SEED, min_track_count=MIN_TRACK_COUNT, params=None, measure_memory=False):
    """Run fit/recommend/eval once and return the result row.

    measure_memory=True adds a peak_mem_mb column: memory added during fit + recommend.
    """
    params = params or {}
    X = sp.load_npz(matrix_path_for_size(processed_dir, size)).tocsr()
    split = load_split(split_path)
    check_split_fits(split, X.shape[0])
    X_train = build_train(X, split)
    n_rows, n_tracks = X.shape
    del X  # build_train made a copy; at 1M the original is another ~500 MB
    assert_no_leakage(X_train, split)
    X_train, kept = filter_rare_tracks(X_train, min_track_count)
    queries = build_queries(X_train, split)

    recommender = build_method(method, params, seed=seed)

    def fit_and_recommend():
        t0 = time.perf_counter()
        recommender.fit(X_train)
        t1 = time.perf_counter()
        recs = recommender.recommend(queries, k=k)
        return recs, t1 - t0, time.perf_counter() - t1

    if measure_memory:
        (recs, fit_time_s, total_query_s), peak_mem_mb = peak_rss_added_mb(fit_and_recommend)
    else:
        recs, fit_time_s, total_query_s = fit_and_recommend()

    assert_valid_recommendations(recs, queries, k=k)
    metric_row = summarize(recs, split.hidden, seed=seed)

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": method,
        "params": json.dumps(params, sort_keys=True),
        "size": size,
        "split": Path(split_path).name,
        "k": k,
        "seed": seed,
        "min_track_count": min_track_count,
        "n_rows": n_rows,
        "n_tracks": n_tracks,
        "n_tracks_kept": int(kept.sum()),
        "n_test": len(split.test_rows),
        "n_empty_queries": int(np.sum(np.diff(queries.indptr) == 0)),
        "fit_time_s": fit_time_s,
        "mean_query_time_s": total_query_s / len(split.test_rows),
        **metric_row,
    }
    if measure_memory:
        row["peak_mem_mb"] = round(peak_mem_mb, 1)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one recommender experiment.")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--size", choices=["10k", "100k", "full"], required=True)
    parser.add_argument("--k", type=int, default=500)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--min-track-count", type=int, default=MIN_TRACK_COUNT,
                        help="drop tracks in fewer training playlists; 0 keeps all")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--split-path", default="data/processed/split.npz",
                        help="use data/processed/split_val.npz while tuning")
    parser.add_argument("--results-csv", default="results/runs.csv")
    lsh = parser.add_argument_group("minhash_lsh options")
    lsh.add_argument("--n-hashes", type=int, default=128)
    lsh.add_argument("--bands", type=int, default=32)
    lsh.add_argument("--rows", type=int, default=4)
    lsh.add_argument("--max-candidates", type=int, default=1000)
    svd = parser.add_argument_group("svd options")
    svd.add_argument("--rank", type=int, default=64)
    svd.add_argument("--svd-method", choices=["power", "scipy"], default="power")
    svd.add_argument("--svd-weighting", choices=["none", "idf"], default="none")
    svd.add_argument("--svd-rescale", action="store_true",
                     help="divide idf-weighted scores back by the weights before ranking")
    svd.add_argument("--svd-dtype", choices=["float64", "float32"], default="float64",
                     help="float32 halves SVD memory (use it for 1M on an 8 GB laptop)")
    svd.add_argument("--svd-ncv", type=int, default=None,
                     help="ARPACK working vectors for --svd-method scipy (default 2k+1); "
                          "lower saves memory at 1M")
    parser.add_argument("--measure-memory", action="store_true",
                        help="add a peak_mem_mb column (memory added during fit + recommend)")
    args = parser.parse_args(argv)

    params = {}
    if args.method == "minhash_lsh":
        params = {"n_hashes": args.n_hashes, "bands": args.bands, "rows": args.rows,
                  "max_candidates": args.max_candidates}
    elif args.method == "svd":
        params = {"rank": args.rank, "method": args.svd_method}
        if args.svd_weighting != "none":  # keep old param strings the same for old runs
            params.update(weighting=args.svd_weighting, rescale=args.svd_rescale)
        if args.svd_ncv is not None:
            params["ncv"] = args.svd_ncv
        if args.svd_dtype != "float64":
            params["dtype"] = args.svd_dtype

    row = run_once(
        method=args.method,
        size=args.size,
        k=args.k,
        processed_dir=Path(args.processed_dir),
        split_path=Path(args.split_path),
        seed=args.seed,
        min_track_count=args.min_track_count,
        params=params,
        measure_memory=args.measure_memory,
    )
    append_result_row(Path(args.results_csv), row)
    print(
        f"wrote result for method={row['method']} size={row['size']} "
        f"recall={row['recall_mean']:.4f} ndcg={row['ndcg_mean']:.4f}"
    )


if __name__ == "__main__":
    main()
