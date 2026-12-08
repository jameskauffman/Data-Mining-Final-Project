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
import os
import platform
import threading
import time
import tracemalloc
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import scipy.sparse as sp

from .baselines import make_recommender
from .exact_knn import ExactJaccardKNNRecommender
from .frequent_itemsets import FrequentItemsetsRecommender
from .metrics import assert_valid_recommendations, summarize
from .minhash_lsh import MinHashLSHFastRecommender
from .split import (
    MIN_TRACK_COUNT, SEED, assert_no_leakage, build_queries, build_train,
    filter_rare_tracks, load_split,
)
from .svd_rec import TruncatedSVDRecommender

# svd_knn is the SVD class with neighbors set, named apart so its rows never mix with plain svd.
METHODS = ("popularity", "random", "minhash_lsh", "exact_knn", "frequent_itemsets", "svd",
           "svd_knn")


@dataclass
class PreparedRun:
    """Everything needed to fit and evaluate one experiment (no raw matrix)."""
    X_train: object
    queries: object
    split: object
    kept: object
    n_rows: int
    n_tracks: int


def prepare_run(size: str, split_path, processed_dir: Path,
                min_track_count: int = MIN_TRACK_COUNT) -> PreparedRun:
    """Load data, build training matrix and query rows, return a PreparedRun.

    Follows the pipeline in plan.md section 4: load, check_split_fits, build_train,
    del X, assert_no_leakage, filter_rare_tracks, build_queries.
    """
    X = sp.load_npz(matrix_path_for_size(processed_dir, size)).tocsr()
    split = load_split(split_path)
    check_split_fits(split, X.shape[0])
    n_rows, n_tracks = X.shape
    X_train = build_train(X, split)
    del X
    assert_no_leakage(X_train, split)
    X_train, kept = filter_rare_tracks(X_train, min_track_count)
    queries = build_queries(X_train, split)
    return PreparedRun(
        X_train=X_train, queries=queries, split=split, kept=kept,
        n_rows=n_rows, n_tracks=n_tracks,
    )


def score_recommendations(recs, prep: PreparedRun, k: int, seed=SEED) -> dict:
    """Validate recs and return the metric dict from summarize."""
    assert_valid_recommendations(recs, prep.queries, k=k)
    return summarize(recs, prep.split.hidden, seed=seed)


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
    if method == "exact_knn":
        return ExactJaccardKNNRecommender(**params)
    if method == "frequent_itemsets":
        return FrequentItemsetsRecommender(**params)
    if method in ("svd", "svd_knn"):
        return TruncatedSVDRecommender(seed=seed, **params)
    raise ValueError(f"unknown method: {method}")


def append_result_row(csv_path: Path, row: dict):
    """Append one result row to a CSV, creating it (with a header) if needed.

    If the row has new columns the file lacks (for example index_size_mb, added after
    older results were written), the file is rewritten once with those columns added
    at the end and left blank for the old rows. Values are always written by column
    name, so nothing lands under the wrong heading.

    Raises if the row is missing a column the file already has, since a blank there
    usually means the run was started with the wrong flags (e.g. no --measure-memory).
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            existing = next(csv.reader(f), None)
        if existing is not None and existing != fieldnames:
            missing = [c for c in existing if c not in row]
            if missing:
                raise ValueError(f"{csv_path} has columns this row lacks: {missing}; "
                                 "write to a new results file")
            fieldnames = existing + [c for c in fieldnames if c not in existing]
            _widen_csv_header(csv_path, fieldnames)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _widen_csv_header(csv_path: Path, fieldnames: list):
    """Rewrite a results CSV with more columns; old rows get blanks in the new ones.

    Writes to a temporary file first and then swaps it in, so a crash midway cannot
    leave a half-written results file.
    """
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        old_rows = list(csv.DictReader(f))
    tmp_path = csv_path.with_name(csv_path.name + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(old_rows)
    os.replace(tmp_path, csv_path)


def frac_short_lists(recs, pad=-1):
    """Share of queries that got fewer than k real songs (their row ends in padding)."""
    return float((recs == pad).any(axis=1).mean())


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
             seed=SEED, min_track_count=MIN_TRACK_COUNT, params=None,
             measure_memory=False, save_recs=None, trace_malloc=False):
    """Run fit/recommend/eval once and return the result row.

    measure_memory=True adds peak_mem_mb (RSS added during fit + recommend).
    save_recs=path saves the (n_queries, k) int32 array as a .npy file.
    trace_malloc=True adds tracemalloc_peak_mb; do not use for timed runs.
    Every row includes index_size_mb, machine, and extra columns.
    """
    params = params or {}
    prep = prepare_run(size, split_path, processed_dir, min_track_count)
    recommender = build_method(method, params, seed=seed)

    def fit_and_recommend():
        t0 = time.perf_counter()
        recommender.fit(prep.X_train)
        t1 = time.perf_counter()
        recs = recommender.recommend(prep.queries, k=k)
        return recs, t1 - t0, time.perf_counter() - t1

    if trace_malloc:
        tracemalloc.start()

    if measure_memory:
        (recs, fit_time_s, total_query_s), peak_mem_mb = peak_rss_added_mb(fit_and_recommend)
    else:
        recs, fit_time_s, total_query_s = fit_and_recommend()

    if trace_malloc:
        _, traced_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        tracemalloc_peak_mb = traced_peak / 2**20

    metric_row = score_recommendations(recs, prep, k=k, seed=seed)  # validates recs first

    if save_recs is not None:
        Path(save_recs).parent.mkdir(parents=True, exist_ok=True)
        np.save(save_recs, recs.astype(np.int32))

    _index_size_fn = getattr(recommender, "index_size_mb", None)
    index_size_val = round(_index_size_fn(), 3) if callable(_index_size_fn) else ""

    machine = json.dumps({
        "cpu_count": os.cpu_count(),
        "machine": platform.machine(),
        "os": platform.system(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
    }, sort_keys=True)

    extra = json.dumps(getattr(recommender, "extra_stats", {}), sort_keys=True)

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": method,
        "params": json.dumps(params, sort_keys=True),
        "size": size,
        "split": Path(split_path).name,
        "k": k,
        "seed": seed,
        "min_track_count": min_track_count,
        "n_rows": prep.n_rows,
        "n_tracks": prep.n_tracks,
        "n_tracks_kept": int(prep.kept.sum()),
        "n_test": len(prep.split.test_rows),
        "n_empty_queries": int(np.sum(np.diff(prep.queries.indptr) == 0)),
        "fit_time_s": fit_time_s,
        "mean_query_time_s": total_query_s / len(prep.split.test_rows),
        **metric_row,
        "frac_short_lists": frac_short_lists(recs),  # every method, so mixed CSVs line up
        "index_size_mb": index_size_val,
        "machine": machine,
        "extra": extra,
    }
    if measure_memory:
        row["peak_mem_mb"] = round(peak_mem_mb, 1)
    if trace_malloc:
        row["tracemalloc_peak_mb"] = round(tracemalloc_peak_mb, 3)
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
    parser.add_argument("--save-recs", metavar="PATH",
                        help="save (n_queries, k) int32 recommendation array as .npy")
    parser.add_argument("--trace-malloc", action="store_true",
                        help="add tracemalloc_peak_mb column; do not use for timed runs")
    lsh = parser.add_argument_group("minhash_lsh options")
    lsh.add_argument("--n-hashes", type=int, default=128)
    lsh.add_argument("--bands", type=int, default=32)
    lsh.add_argument("--rows", type=int, default=4)
    lsh.add_argument("--max-candidates", type=int, default=1000,
                     help="cap candidates per query; 0 means no cap")
    lsh.add_argument("--weight-power", type=float, default=1.0,
                     help="sharpen neighbor votes: vote = jaccard ** weight_power "
                          "(minhash_lsh and exact_knn)")
    knn = parser.add_argument_group("exact_knn options")
    knn.add_argument("--n-neighbors", type=int, default=50,
                     help="how many exact-Jaccard neighbors vote")

    itemsets = parser.add_argument_group("frequent_itemsets options")
    itemsets.add_argument("--min-support", type=int, default=20)
    itemsets.add_argument("--min-confidence", type=float, default=0.05)
    itemsets.add_argument("--max-tracks", type=int, default=2000)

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
    svd.add_argument("--svd-neighbors", type=int, default=None,
                     help="svd_knn only: vote from this many nearest training playlists")
    parser.add_argument("--measure-memory", action="store_true",
                        help="add a peak_mem_mb column (memory added during fit + recommend)")
    args = parser.parse_args(argv)

    params = {}
    if args.method == "frequent_itemsets":
        params = {
            "min_support": args.min_support,
            "min_confidence": args.min_confidence,
            "max_tracks": args.max_tracks,
        }
    elif args.method == "minhash_lsh":
        params = {"n_hashes": args.n_hashes, "bands": args.bands, "rows": args.rows,
                  "max_candidates": args.max_candidates}
        if args.weight_power != 1.0:
            params["weight_power"] = args.weight_power
    elif args.method == "exact_knn":
        params = {"n_neighbors": args.n_neighbors}
        if args.weight_power != 1.0:
            params["weight_power"] = args.weight_power
    elif args.method in ("svd", "svd_knn"):
        if (args.method == "svd_knn") != (args.svd_neighbors is not None):
            parser.error("--svd-neighbors goes with --method svd_knn, and svd_knn needs it")
        params = {"rank": args.rank, "method": args.svd_method}
        if args.svd_weighting != "none":  # keep old param strings the same for old runs
            params.update(weighting=args.svd_weighting, rescale=args.svd_rescale)
        if args.svd_ncv is not None:
            params["ncv"] = args.svd_ncv
        if args.svd_dtype != "float64":
            params["dtype"] = args.svd_dtype
        if args.svd_neighbors is not None:
            params["neighbors"] = args.svd_neighbors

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
        save_recs=args.save_recs,
        trace_malloc=args.trace_malloc,
    )
    append_result_row(Path(args.results_csv), row)
    print(
        f"wrote result for method={row['method']} size={row['size']} "
        f"recall={row['recall_mean']:.4f} ndcg={row['ndcg_mean']:.4f}"
    )


if __name__ == "__main__":
    main()
