"""CLI runner for one recommender experiment (plan.md task T5)."""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .baselines import make_recommender
from .metrics import assert_valid_recommendations, summarize
from .minhash_lsh import MinHashLSHRecommender
from .split import SEED, Split, assert_no_leakage, build_queries, build_train, load_split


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


def restrict_split_to_rows(split: Split, n_rows: int) -> Split:
    """Keep only split rows that exist in a matrix with n_rows rows."""
    keep = split.test_rows < n_rows
    if not np.any(keep):
        raise ValueError("split has no test rows inside this matrix size")
    kept_rows = split.test_rows[keep]
    kept_hidden = [h for h, k in zip(split.hidden, keep) if k]
    return Split(test_rows=kept_rows, hidden=kept_hidden, seed=split.seed)


def build_method(method: str, seed=SEED):
    """Build one configured recommender."""
    if method in ("popularity", "random"):
        return make_recommender(method, seed=seed)
    if method == "minhash_lsh":
        return MinHashLSHRecommender(seed=seed)
    raise ValueError(f"unknown method: {method}")


def append_result_row(csv_path: Path, row: dict):
    """Append one result row to a CSV, creating parent folders as needed."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_once(method: str, size: str, k: int, processed_dir: Path, split_path: Path, seed=SEED):
    """Run fit/recommend/eval once and return the result row."""
    X = sp.load_npz(matrix_path_for_size(processed_dir, size)).tocsr()
    split = restrict_split_to_rows(load_split(split_path), X.shape[0])
    X_train = build_train(X, split)
    assert_no_leakage(X_train, split)
    queries = build_queries(X_train, split)

    recommender = build_method(method, seed=seed)
    t0 = time.perf_counter()
    recommender.fit(X_train)
    fit_time_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    recs = recommender.recommend(queries, k=k)
    total_query_s = time.perf_counter() - t1

    assert_valid_recommendations(recs, queries, k=k)
    metric_row = summarize(recs, split.hidden, seed=seed)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": method,
        "size": size,
        "k": k,
        "seed": seed,
        "n_rows": X.shape[0],
        "n_tracks": X.shape[1],
        "n_test": len(split.test_rows),
        "fit_time_s": fit_time_s,
        "mean_query_time_s": total_query_s / len(split.test_rows),
        **metric_row,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one recommender experiment.")
    parser.add_argument("--method", choices=["popularity", "random", "minhash_lsh"], required=True)
    parser.add_argument("--size", choices=["10k", "100k", "full"], required=True)
    parser.add_argument("--k", type=int, default=500)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--split-path", default="data/processed/split.npz")
    parser.add_argument("--results-csv", default="results/runs.csv")
    args = parser.parse_args(argv)

    row = run_once(
        method=args.method,
        size=args.size,
        k=args.k,
        processed_dir=Path(args.processed_dir),
        split_path=Path(args.split_path),
        seed=args.seed,
    )
    append_result_row(Path(args.results_csv), row)
    print(
        f"wrote result for method={row['method']} size={row['size']} "
        f"recall={row['recall_mean']:.4f} ndcg={row['ndcg_mean']:.4f}"
    )


if __name__ == "__main__":
    main()
