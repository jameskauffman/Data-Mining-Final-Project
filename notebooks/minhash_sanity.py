"""LSH sanity check and the exact-neighbor upper bound (docs/minhash_plan.md, task M4).

Run from the repo root (validation split only, the test split is never read here):

    python -m notebooks.minhash_sanity neighbors --size 10k     # also 100k, full
    python -m notebooks.minhash_sanity knn-tune --size 10k      # also 100k, full
    python -m notebooks.minhash_sanity knn-best                 # writes results/exact_knn_best.json

neighbors -> results/minhash_neighbor_recall.csv   (figure F5)
             results/minhash_neighbor_jaccard.npz  (histogram in figure F1)
    For each validation query, the true top-N Jaccard neighbors (exact, from
    src/exact_knn.py) and the LSH bucket-mates for each tuning banding. LSH neighbor
    recall@N = the share of the true top N that LSH finds (bucket-mates before the
    max_candidates cap, since the cap is a query-time choice). The query's own training
    row (hidden tracks removed, Jaccard 1) is left out of both lists. The first queries
    are also checked against minhash_lsh.exact_jaccard, an independent formula.

knn-tune  -> results/exact_knn_tune.csv
    Validation Recall@500 of ExactJaccardKNNRecommender for n_neighbors x weight_power.

knn-best  -> results/exact_knn_best.json
    The same picking rule as MinHash, fixed in advance (docs/minhash_plan.md section 3):
    highest validation recall at 1M; within 0.005 of it, the lowest query time.

Every subcommand skips work already in its output file, so it can be stopped and rerun.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.exact_knn import ExactJaccardKNNRecommender, top_n_by_score
from src.minhash_lsh import MinHashLSHFastRecommender, exact_jaccard, set_signature
from src.run_experiment import append_result_row, prepare_run, score_recommendations
from src.split import MIN_TRACK_COUNT, SEED

VAL = "data/processed/split_val.npz"
PROCESSED = Path("data/processed")
RESULTS = Path("results")
RECALL_CSV = RESULTS / "minhash_neighbor_recall.csv"
JACCARD_NPZ = RESULTS / "minhash_neighbor_jaccard.npz"
KNN_TUNE_CSV = RESULTS / "exact_knn_tune.csv"
KNN_BEST_JSON = RESULTS / "exact_knn_best.json"
MINHASH_BEST_JSON = RESULTS / "minhash_best.json"
K = 500

# (n_hashes, bands, rows): the bandings in figure F1, plus the picked one if it exists.
BANDINGS = [(128, 32, 4), (128, 64, 2), (128, 128, 1), (256, 256, 1)]
NS = (10, 50, 100, 500)
HIST_TOP = 50  # top-50 neighbor Jaccards go into the F1 histogram
N_BRUTE_CHECK = 20

KNN_NEIGHBORS = (25, 50, 100, 200, 500, 1000)
KNN_POWERS = (1.0, 2.0)
RECALL_TIE = 0.005


# ---------------------------------------------------------------------------
# Pure helpers (unit tested without the real data)
# ---------------------------------------------------------------------------

def neighbor_recall(found, true_top):
    """Share of true_top that is in found (NaN if true_top is empty)."""
    if len(true_top) == 0:
        return np.nan
    return float(np.isin(true_top, found).mean())


def drop_row(rows, values, row):
    """rows and values without the entry for one row (the query's own row)."""
    keep = rows != row
    return rows[keep], values[keep]


def bandings_to_run(picked=None):
    """The fixed bandings, plus the picked MinHash banding if it is not already there."""
    out = list(BANDINGS)
    if picked is not None:
        b = (int(picked["n_hashes"]), int(picked["bands"]), int(picked["rows"]))
        if b not in out:
            out.append(b)
    return out


def done_bandings(csv_path, size):
    """(n_hashes, bands, rows) already in the neighbor-recall CSV for this size."""
    csv_path = Path(csv_path)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    d = pd.read_csv(csv_path)
    d = d[d["size"] == size]
    return {(int(a), int(b), int(c)) for a, b, c in zip(d["n_hashes"], d["bands"], d["rows"])}


def knn_done(csv_path, size):
    """(n_neighbors, weight_power) already in the kNN tuning CSV for this size."""
    csv_path = Path(csv_path)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    d = pd.read_csv(csv_path)
    d = d[d["size"] == size]
    return {(int(n), float(p)) for n, p in zip(d["n_neighbors"], d["weight_power"])}


def pick_knn(df, size="full", tie=RECALL_TIE):
    """The fixed rule: best validation recall at `size`; within `tie`, fastest queries."""
    d = df[df["size"] == size]
    if d.empty:
        return None
    near = d[d["recall_mean"] >= d["recall_mean"].max() - tie]
    row = near.sort_values(["mean_query_time_s", "recall_mean"], ascending=[True, False]).iloc[0]
    return {"n_neighbors": int(row["n_neighbors"]), "weight_power": float(row["weight_power"]),
            "validation_recall": float(row["recall_mean"]), "size_picked_on": size}


def save_npz_key(path, key, values):
    """Add or replace one array in an .npz file, keeping the others."""
    path = Path(path)
    arrays = dict(np.load(path)) if path.exists() else {}
    arrays[key] = np.asarray(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


# ---------------------------------------------------------------------------
# neighbors: LSH neighbor recall vs exact Jaccard neighbors
# ---------------------------------------------------------------------------

def exact_top_lists(knn, prep, n_max):
    """Per query: the true top n_max neighbor rows and Jaccards, own row left out.

    Also checks the first queries against minhash_lsh.exact_jaccard (independent
    formula on the same matrix) and stops if they disagree.
    """
    tops = []
    q = prep.queries
    for i, own_row in enumerate(prep.split.test_rows):
        tracks = q.indices[q.indptr[i]:q.indptr[i + 1]]
        rows, jac = knn.jaccard_all(tracks)
        if i < N_BRUTE_CHECK and len(rows):
            check = rows[:2000]
            ref = exact_jaccard(prep.X_train, np.full(len(check), own_row), check)
            if not np.allclose(ref, jac[:2000]):
                raise AssertionError(f"exact Jaccard disagrees with brute force on query {i}")
        rows, jac = drop_row(rows, jac, own_row)
        tops.append(top_n_by_score(rows, jac, n_max))
    return tops


def neighbors(args):
    picked = (json.loads(MINHASH_BEST_JSON.read_text()) if MINHASH_BEST_JSON.exists()
              else None)
    todo = [b for b in bandings_to_run(picked) if b not in done_bandings(RECALL_CSV, args.size)]
    have_hist = JACCARD_NPZ.exists() and f"jaccard_{args.size}" in np.load(JACCARD_NPZ).files
    if not todo and have_hist:
        print("nothing to do for this size")
        return
    prep = prepare_run(args.size, VAL, PROCESSED, MIN_TRACK_COUNT)
    knn = ExactJaccardKNNRecommender()
    knn.fit(prep.X_train)
    t0 = time.perf_counter()
    tops = exact_top_lists(knn, prep, max(NS))
    print(f"{args.size}: exact neighbors for {len(tops)} queries in "
          f"{time.perf_counter() - t0:.1f}s (first {N_BRUTE_CHECK} match brute force)", flush=True)
    hist = np.concatenate([jac[:HIST_TOP] for _, jac in tops])
    save_npz_key(JACCARD_NPZ, f"jaccard_{args.size}", hist)
    del knn

    q = prep.queries
    for n_hashes in dict.fromkeys(b[0] for b in todo):
        rec = MinHashLSHFastRecommender(n_hashes=n_hashes, bands=n_hashes, rows=1, seed=SEED)
        rec.fit(prep.X_train)
        for _, bands, rows in (b for b in todo if b[0] == n_hashes):
            rec.set_banding(bands, rows)
            recalls = {n: [] for n in NS}
            n_cands = []
            for i, own_row in enumerate(prep.split.test_rows):
                tracks = q.indices[q.indptr[i]:q.indptr[i + 1]]
                if len(tracks) == 0:
                    continue  # empty query: no neighbors of any kind
                cands = rec._find_candidates(set_signature(tracks, rec.a, rec.b))
                cands = cands[cands != own_row]
                n_cands.append(len(cands))
                true_rows = tops[i][0]
                for n in NS:
                    r = neighbor_recall(cands, true_rows[:n])
                    if not np.isnan(r):
                        recalls[n].append(r)
            for n in NS:
                append_result_row(RECALL_CSV, {
                    "size": args.size, "n_hashes": n_hashes, "bands": bands, "rows": rows,
                    "n_neighbors": n, "neighbor_recall": float(np.mean(recalls[n])),
                    "n_queries": len(recalls[n]), "mean_candidates": float(np.mean(n_cands)),
                    "median_candidates": float(np.median(n_cands))})
            print(f"{args.size} {n_hashes} hashes {bands}x{rows}: " + ", ".join(
                f"recall@{n}={np.mean(recalls[n]):.3f}" for n in NS)
                + f", median candidates {np.median(n_cands):.0f}", flush=True)


# ---------------------------------------------------------------------------
# knn-tune and knn-best
# ---------------------------------------------------------------------------

def knn_tune(args):
    done = knn_done(KNN_TUNE_CSV, args.size)
    todo = [(n, p) for n in KNN_NEIGHBORS for p in KNN_POWERS if (n, p) not in done]
    if not todo:
        print("nothing to do for this size")
        return
    prep = prepare_run(args.size, VAL, PROCESSED, MIN_TRACK_COUNT)
    knn = ExactJaccardKNNRecommender()
    t0 = time.perf_counter()
    knn.fit(prep.X_train)
    fit_time = time.perf_counter() - t0
    for n, p in todo:
        knn.n_neighbors = knn.max_candidates = n
        knn.weight_power = p
        t0 = time.perf_counter()
        recs = knn.recommend(prep.queries, k=K)
        query_total = time.perf_counter() - t0
        metrics = score_recommendations(recs, prep, k=K, seed=SEED)
        row = {"size": args.size, "n_neighbors": n, "weight_power": p, "fit_time_s": fit_time,
               "mean_query_time_s": query_total / len(prep.split.test_rows), **metrics,
               "index_size_mb": knn.index_size_mb(), **knn.extra_stats}
        append_result_row(KNN_TUNE_CSV, row)
        print(f"{args.size} n_neighbors={n} p={p:g} recall={metrics['recall_mean']:.4f} "
              f"q={row['mean_query_time_s'] * 1e3:.1f}ms", flush=True)


def knn_best(args):
    df = pd.read_csv(KNN_TUNE_CSV)
    for size in ["10k", "100k", "full"]:
        d = df[df["size"] == size]
        if not d.empty:
            print(f"\n{size} (validation):")
            print(d.sort_values("recall_mean", ascending=False)[
                ["n_neighbors", "weight_power", "recall_mean", "mean_query_time_s"]
            ].head(6).to_string(index=False))
    pick = pick_knn(df, args.size)
    if pick is None:
        raise SystemExit(f"no rows at size {args.size} yet; run knn-tune --size {args.size}")
    KNN_BEST_JSON.write_text(json.dumps(pick, indent=2) + "\n")
    print(f"\nPicked at {args.size}: {pick}\nWrote {KNN_BEST_JSON}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in [("neighbors", neighbors), ("knn-tune", knn_tune)]:
        p = sub.add_parser(name)
        p.add_argument("--size", required=True, choices=["10k", "100k", "full"])
        p.set_defaults(fn=fn)
    p = sub.add_parser("knn-best")
    p.add_argument("--size", default="full", choices=["10k", "100k", "full"],
                   help="size the rule is applied at (1M unless it has not run yet)")
    p.set_defaults(fn=knn_best)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
