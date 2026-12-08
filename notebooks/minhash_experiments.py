"""Every MinHash/LSH experiment the final report needs (docs/minhash_plan.md, task M3).

Run from the repo root:

    python -m notebooks.minhash_experiments tune --size 10k
    python -m notebooks.minhash_experiments tune --size 100k
    python -m notebooks.minhash_experiments tune --size full      # slow, run in the background
    python -m notebooks.minhash_experiments best                  # prints the top configs and the pick
    python -m notebooks.minhash_experiments scale --config results/minhash_best.json
    python -m notebooks.minhash_experiments ablation --config results/minhash_best.json
    python -m notebooks.minhash_experiments plot

tune     -> results/minhash_tune.csv      (validation split only; every row is written as soon
                                           as it finishes, and configs already in the CSV are skipped)
scale    -> results/minhash_scale.csv     (test split, 3 repeats, a fresh process for each)
            results/minhash_tracemalloc.csv (one --trace-malloc run per size)
ablation -> results/minhash_ablation.csv  (--min-track-count 0, test split)
plot     -> figures/minhash_*.png         (F1 to F5)

The test split is never used by `tune` (plan.md T16).
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.minhash_lsh import (MinHashLSHFastRecommender, estimate_jaccard, make_hash_params,
                             set_signature)
from src.run_experiment import append_result_row, prepare_run, score_recommendations
from src.split import MIN_TRACK_COUNT, SEED

VAL = "data/processed/split_val.npz"
TEST = "data/processed/split.npz"
PROCESSED = Path("data/processed")
RESULTS = Path("results")
FIGURES = Path("figures")
TUNE_CSV = RESULTS / "minhash_tune.csv"
BEST_JSON = RESULTS / "minhash_best.json"
K = 500

# The grid from docs/minhash_plan.md section 3. Lists are in the order they are run: the
# settings most likely to win go first, so a crash or deadline still leaves useful rows.
N_HASHES_ORDER = (128, 256, 64)
ROWS_ORDER = (1, 2, 3, 4)
MAX_CANDIDATES_ORDER = (1000, 4000, 250, 0)  # 0 means no cap
POWERS_ORDER = (1.0, 2.0)
RECALL_TIE = 0.005  # section 3: within this recall, prefer the faster config


# ---------------------------------------------------------------------------
# Pure helpers (unit tested without the real data)
# ---------------------------------------------------------------------------

def grid_order(n_hashes=N_HASHES_ORDER, rows=ROWS_ORDER, max_candidates=MAX_CANDIDATES_ORDER,
               powers=POWERS_ORDER):
    """Every (n_hashes, rows, max_candidates, weight_power) config, in run order.

    n_hashes is the outermost loop (signatures are the expensive part), then rows (bucket
    tables), then the two query-only knobs.
    """
    return [(nh, r, mc, p) for nh in n_hashes for r in rows
            for mc in max_candidates for p in powers]


def config_key(size, n_hashes, rows, max_candidates, weight_power):
    """Hashable identity of one tuning row."""
    return (str(size), int(n_hashes), int(rows), int(max_candidates), float(weight_power))


def done_keys(csv_path):
    """Set of config_keys already in the tuning CSV (empty if the file does not exist)."""
    csv_path = Path(csv_path)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    df = pd.read_csv(csv_path)
    return {config_key(r["size"], r["n_hashes"], r["rows"], r["max_candidates"], r["weight_power"])
            for _, r in df.iterrows()}


def pending_configs(size, done, grid=None):
    """The configs in `grid` (default: the full grid) that are not in `done`, in order."""
    grid = grid_order() if grid is None else grid
    return [cfg for cfg in grid if config_key(size, *cfg) not in done]


def top_configs(df, size, n=10):
    """The n best rows for one size by validation Recall@500 (ties: faster queries first)."""
    d = df[df["size"] == size]
    return d.sort_values(["recall_mean", "mean_query_time_s"], ascending=[False, True]).head(n)


def pick_config(df, size="full", tie=RECALL_TIE):
    """The picking rule fixed in advance (docs/minhash_plan.md section 3).

    Highest validation Recall@500 at `size` (1M by default). Among configs within `tie` of
    that recall, the one with the lowest mean query time. Returns a dict with the knobs, or
    None if there are no rows for that size.
    """
    d = df[df["size"] == size]
    if d.empty:
        return None
    near = d[d["recall_mean"] >= d["recall_mean"].max() - tie]
    row = near.sort_values(["mean_query_time_s", "recall_mean"], ascending=[True, False]).iloc[0]
    return {"n_hashes": int(row["n_hashes"]), "bands": int(row["bands"]), "rows": int(row["rows"]),
            "max_candidates": int(row["max_candidates"]),
            "weight_power": float(row["weight_power"]),
            "validation_recall": float(row["recall_mean"]), "size_picked_on": size}


def run_command(config, size, split, out_csv, extra_flags=(), repeat_save=None):
    """The argv for one fresh-process `src.run_experiment` run of a MinHash config."""
    cmd = [sys.executable, "-m", "src.run_experiment", "--method", "minhash_lsh",
           "--size", size, "--split-path", split, "--results-csv", str(out_csv),
           "--n-hashes", str(config["n_hashes"]), "--bands", str(config["bands"]),
           "--rows", str(config["rows"]), "--max-candidates", str(config["max_candidates"]),
           "--weight-power", str(config["weight_power"])]
    if repeat_save:
        cmd += ["--save-recs", str(repeat_save)]
    return cmd + list(extra_flags)


def count_runs(csv_path, size):
    """How many rows for this size are already in a results CSV."""
    csv_path = Path(csv_path)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return 0
    return int((pd.read_csv(csv_path)["size"] == size).sum())


def controlled_pairs(n_pairs, n_tracks=5000, set_size=60, seed=SEED):
    """Pairs of sets with true Jaccard spread over 0 to 0.9 (for figure F4).

    Returns two lists of sorted int arrays. Each pair shares s tracks out of set_size, so
    its Jaccard is s / (2 * set_size - s).
    """
    rng = np.random.default_rng(seed)
    a_sets, b_sets = [], []
    for i in range(n_pairs):
        shared = int(round(i / max(n_pairs - 1, 1) * 0.9 * 2 * set_size / 1.9))
        pool = rng.choice(n_tracks, size=2 * set_size - shared, replace=False)
        a_sets.append(np.sort(pool[:set_size]))
        b_sets.append(np.sort(np.concatenate([pool[:shared], pool[set_size:]])))
    return a_sets, b_sets


def s_curve(s, bands, rows):
    """P(two sets with Jaccard s share at least one bucket) = 1 - (1 - s^r)^b."""
    s = np.asarray(s, dtype=float)
    return 1 - (1 - s ** rows) ** bands


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def tune(args):
    """Loop the grid on the validation split, one row per config, resumable."""
    done = done_keys(TUNE_CSV)
    todo = pending_configs(args.size, done, grid_order(args.n_hashes, args.rows_list))
    if not todo:
        print("nothing to do, every config for this size is already in the CSV")
        return
    prep = prepare_run(args.size, VAL, PROCESSED, MIN_TRACK_COUNT)
    print(f"{len(todo)} configs to run at {args.size}", flush=True)

    for n_hashes in dict.fromkeys(cfg[0] for cfg in todo):
        rec = MinHashLSHFastRecommender(n_hashes=n_hashes, bands=n_hashes, rows=1, seed=SEED)
        t0 = time.perf_counter()
        rec.fit(prep.X_train)  # signatures + the rows=1 tables
        fit_total = time.perf_counter() - t0
        t0 = time.perf_counter()
        rec.set_banding(n_hashes, 1)  # time the table build on its own
        tables_rows1 = time.perf_counter() - t0
        sig_time = max(fit_total - tables_rows1, 0.0)

        for rows in dict.fromkeys(cfg[1] for cfg in todo if cfg[0] == n_hashes):
            bands = n_hashes // rows
            t0 = time.perf_counter()
            rec.set_banding(bands, rows)
            table_time = time.perf_counter() - t0
            for _, _, max_cand, power in (c for c in todo if c[0] == n_hashes and c[1] == rows):
                rec.max_candidates = max_cand
                rec.weight_power = power
                t0 = time.perf_counter()
                recs = rec.recommend(prep.queries, k=K)
                query_total = time.perf_counter() - t0
                metrics = score_recommendations(recs, prep, k=K, seed=SEED)
                row = {"size": args.size, "n_hashes": n_hashes, "bands": bands, "rows": rows,
                       "max_candidates": max_cand, "weight_power": power,
                       "sig_time_s": sig_time, "table_time_s": table_time,
                       "fit_time_s": sig_time + table_time,
                       "mean_query_time_s": query_total / len(prep.split.test_rows),
                       **metrics, "index_size_mb": rec.index_size_mb(), **rec.extra_stats}
                append_result_row(TUNE_CSV, row)
                print(f"{args.size} h={n_hashes} {bands}x{rows} cap={max_cand} p={power:g} "
                      f"recall={metrics['recall_mean']:.4f} q={row['mean_query_time_s']*1e3:.1f}ms",
                      flush=True)


def best(args):
    """Print the top configs per size and the pick by the fixed rule. Writes nothing."""
    df = pd.read_csv(TUNE_CSV)
    cols = ["n_hashes", "bands", "rows", "max_candidates", "weight_power", "recall_mean",
            "ndcg_mean", "mean_query_time_s", "fit_time_s", "index_size_mb"]
    for size in ["10k", "100k", "full"]:
        top = top_configs(df, size)
        if top.empty:
            continue
        print(f"\nTop 10 at {size} (validation):")
        print(top[cols].to_string(index=False))
        print(f"Pick by rule at {size}: {pick_config(df, size)}")
    print("\nThe final choice at 1M is written to results/minhash_best.json by Claude Code (M7).")


def _load_config(path):
    config = json.loads(Path(path).read_text())
    for key in ("n_hashes", "bands", "rows", "max_candidates", "weight_power"):
        if key not in config:
            raise SystemExit(f"{path} is missing '{key}'")
    return config


def scale(args):
    """Test split, 3 repeats per size, a new process per run, plus one tracemalloc run."""
    config = _load_config(args.config)
    out = RESULTS / "minhash_scale.csv"
    for size in args.sizes:
        have = count_runs(out, size)
        for repeat in range(have, args.repeats):
            save = f"results/recs/minhash_{size}.npy" if repeat == 0 else None
            cmd = run_command(config, size, TEST, out, ["--measure-memory"], save)
            print(" ".join(cmd[1:]), flush=True)
            subprocess.run(cmd, check=True)
    trace_out = RESULTS / "minhash_tracemalloc.csv"
    for size in args.sizes:
        if count_runs(trace_out, size) == 0:
            cmd = run_command(config, size, TEST, trace_out, ["--trace-malloc"])
            print(" ".join(cmd[1:]), flush=True)
            subprocess.run(cmd, check=True)


def ablation(args):
    """The picked config with no rare-track filter, test split, one run per size."""
    config = _load_config(args.config)
    out = RESULTS / "minhash_ablation.csv"
    for size in args.sizes:
        if count_runs(out, size) == 0:
            cmd = run_command(config, size, TEST, out, ["--min-track-count", "0"])
            print(" ".join(cmd[1:]), flush=True)
            subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# Figures F1 to F5
# ---------------------------------------------------------------------------

def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    sizes = ["10k", "100k", "full"]
    tune_df = pd.read_csv(TUNE_CSV) if TUNE_CSV.exists() else None
    picked = _load_config(BEST_JSON) if BEST_JSON.exists() else None
    if picked is None:
        print(f"{BEST_JSON} not found yet: F1 and F3 skip the 'picked' banding")

    _plot_s_curve(plt, picked)
    if tune_df is not None:
        _plot_heatmap(plt, tune_df, sizes)
        _plot_max_candidates(plt, tune_df, picked, sizes)
    _plot_jaccard_estimate(plt)
    _plot_neighbor_recall(plt, sizes)
    print(f"Saved plots to {FIGURES}/")


def _plot_s_curve(plt, picked):
    """F1. Candidate probability vs Jaccard, over real top-50 neighbor Jaccards (from M4)."""
    s = np.linspace(0, 1, 800)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    handles = []
    npz = RESULTS / "minhash_neighbor_jaccard.npz"
    if npz.exists():
        data = np.load(npz)
        ax2 = ax.twinx()
        greys = {"10k": "#CCCCCC", "100k": "#999999", "full": "#555555"}
        for size in ["10k", "100k", "full"]:  # arrays are named jaccard_<size>
            if f"jaccard_{size}" not in data.files:
                continue
            _, _, patches = ax2.hist(np.ravel(data[f"jaccard_{size}"]), bins=100, range=(0, 1),
                                     density=True, histtype="stepfilled", alpha=0.45,
                                     color=greys[size],
                                     label=f"true top-50 neighbors, {'1M' if size == 'full' else size}")
            handles.append(patches[0])
        ax2.set_ylabel("density of real neighbors' Jaccard")
        ax.set_zorder(ax2.get_zorder() + 1)  # curves on top of the histogram
        ax.patch.set_visible(False)
    else:
        print(f"{npz} not found (run notebooks.minhash_sanity neighbors): "
              "F1 drawn without the histogram")
    bandings = [(32, 4), (64, 2), (128, 1), (256, 1)]
    if picked:
        bandings.append((picked["bands"], picked["rows"]))
    curve_colors = ["#CC79A7", "#E69F00", "#0072B2", "#D55E00", "#000000"]
    for (bands, rows), color in zip(dict.fromkeys(bandings), curve_colors):
        picked_here = picked and (bands, rows) == (picked["bands"], picked["rows"])
        line, = ax.plot(s, s_curve(s, bands, rows), color=color, linewidth=2,
                        linestyle="--" if picked_here else "-",
                        label=f"{bands}x{rows} (threshold {(1 / bands) ** (1 / rows):.3f})"
                              + (", picked" if picked_here else ""))
        handles.insert(len(handles), line)
    ax.set_xlim(0, 0.7)
    ax.set_xlabel("true Jaccard of the two playlists")
    ax.set_ylabel("P(become LSH candidates)")
    ax.set_title("LSH S-curves vs where real neighbors sit (validation queries)")
    ax.legend(handles=handles, loc="center right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "minhash_s_curve.png", dpi=150)
    plt.close(fig)


def _plot_heatmap(plt, df, sizes):
    """F2. Best validation recall per (n_hashes, rows) cell, one panel per size."""
    present = [s for s in sizes if (df["size"] == s).any()]
    if not present:
        return
    fig, axes = plt.subplots(1, len(present), figsize=(4.2 * len(present), 3.6), squeeze=False)
    for ax, size in zip(axes[0], present):
        d = df[df["size"] == size]
        grid = d.groupby(["n_hashes", "rows"])["recall_mean"].max().unstack()
        grid = grid.reindex(index=sorted(grid.index), columns=sorted(grid.columns))
        im = ax.imshow(grid.values, cmap="viridis", aspect="auto", origin="lower")
        ax.set_xticks(range(len(grid.columns)), grid.columns)
        ax.set_yticks(range(len(grid.index)), grid.index)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="white", fontsize=8)
        ax.set_xlabel("rows per band")
        ax.set_ylabel("n_hashes")
        ax.set_title(f"{size} playlists")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Validation Recall@500 (best max_candidates and p in each cell)")
    fig.tight_layout()
    fig.savefig(FIGURES / "minhash_tune_heatmap.png", dpi=150)
    plt.close(fig)


def _plot_max_candidates(plt, df, picked, sizes):
    """F3. Recall vs max_candidates for the picked banding, one line per size."""
    if picked is None:
        print("F3 needs results/minhash_best.json, skipped")
        return
    d = df[(df["n_hashes"] == picked["n_hashes"]) & (df["rows"] == picked["rows"])]
    caps = sorted(c for c in d["max_candidates"].unique() if c > 0)
    no_cap_x = max(caps) * 4 if caps else 1
    fig, ax = plt.subplots(figsize=(6, 4))
    for size, color in zip(sizes, ["#56B4E9", "#0072B2", "#D55E00"]):
        for power, style in ((1.0, "-"), (2.0, "--")):
            s = d[(d["size"] == size) & (d["weight_power"] == power)].copy()
            if s.empty:
                continue
            s["x"] = s["max_candidates"].where(s["max_candidates"] > 0, no_cap_x)
            s = s.sort_values("x")
            ax.plot(s["x"], s["recall_mean"], style, marker="o", color=color,
                    label=f"{'1M' if size == 'full' else size}, p={power:g}")
    ax.set_xscale("log")
    ax.set_xticks(caps + [no_cap_x], [str(c) for c in caps] + ["no cap"])
    ax.set_xlabel("max_candidates")
    ax.set_ylabel("Recall@500 (validation)")
    ax.set_title(f"Candidate cap, banding {picked['bands']}x{picked['rows']}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "minhash_max_candidates.png", dpi=150)
    plt.close(fig)


def _plot_jaccard_estimate(plt, n_hashes=128, n_pairs=1000):
    """F4. Estimated vs exact Jaccard on controlled-overlap pairs, with the 3-sigma band."""
    a_sets, b_sets = controlled_pairs(n_pairs)
    a, b = make_hash_params(n_hashes, SEED)
    exact = np.array([len(np.intersect1d(x, y)) / len(np.union1d(x, y))
                      for x, y in zip(a_sets, b_sets)])
    est = np.array([estimate_jaccard(set_signature(x, a, b), set_signature(y, a, b))
                    for x, y in zip(a_sets, b_sets)])
    band = 3 * np.sqrt(exact * (1 - exact) / n_hashes)
    order = np.argsort(exact)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.fill_between(exact[order], exact[order] - band[order], exact[order] + band[order],
                    color="#999999", alpha=0.3, label=r"$\pm 3\sqrt{J(1-J)/n}$")
    ax.scatter(exact, est, s=6, color="#0072B2", label="1,000 pairs")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("exact Jaccard")
    ax.set_ylabel(f"MinHash estimate ({n_hashes} hashes)")
    ax.set_title(f"MAE {np.abs(est - exact).mean():.3f}, "
                 f"{100 * (np.abs(est - exact) <= band).mean():.1f}% inside the band")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "minhash_jaccard_estimate.png", dpi=150)
    plt.close(fig)


def _plot_neighbor_recall(plt, sizes):
    """F5. LSH neighbor recall@N vs N, one panel per banding, one line per size.

    Reads results/minhash_neighbor_recall.csv from `python -m notebooks.minhash_sanity
    neighbors` (columns size, n_hashes, bands, rows, n_neighbors, neighbor_recall,
    median_candidates).
    """
    path = RESULTS / "minhash_neighbor_recall.csv"
    if not path.exists():
        print(f"{path} not found (run notebooks.minhash_sanity neighbors): F5 skipped")
        return
    df = pd.read_csv(path)
    bandings = sorted({(int(h), int(b), int(r)) for h, b, r in
                       zip(df["n_hashes"], df["bands"], df["rows"])},
                      key=lambda x: (x[2], -x[0]), reverse=True)
    fig, axes = plt.subplots(1, len(bandings), figsize=(3.6 * len(bandings), 3.8),
                             sharey=True, squeeze=False)
    colors = {"10k": "#56B4E9", "100k": "#0072B2", "full": "#D55E00"}
    for ax, (nh, bands, rows) in zip(axes[0], bandings):
        d = df[(df["n_hashes"] == nh) & (df["bands"] == bands) & (df["rows"] == rows)]
        for size in sizes:
            s = d[d["size"] == size].sort_values("n_neighbors")
            if s.empty:
                continue
            label = "1M" if size == "full" else size
            label += f" (median {s['median_candidates'].iloc[0]:,.0f} cand.)"
            ax.plot(s["n_neighbors"], s["neighbor_recall"], marker="o", color=colors[size],
                    label=label)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{bands}x{rows} ({nh} hashes)")
        ax.set_xlabel("N (true nearest neighbors)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, loc="lower left")
    axes[0][0].set_ylabel("LSH neighbor recall@N")
    fig.suptitle("Share of the true top-N Jaccard neighbors that LSH puts in the candidate set "
                 "(validation)")
    fig.tight_layout()
    fig.savefig(FIGURES / "minhash_neighbor_recall.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("tune")
    p.add_argument("--size", required=True, choices=["10k", "100k", "full"])
    p.add_argument("--n-hashes", type=int, nargs="+", default=list(N_HASHES_ORDER))
    p.add_argument("--rows-list", type=int, nargs="+", default=list(ROWS_ORDER))
    p.set_defaults(fn=tune)

    sub.add_parser("best").set_defaults(fn=best)

    for name, fn, sizes in [("scale", scale, ["10k", "100k", "full"]),
                            ("ablation", ablation, ["100k", "full"])]:
        p = sub.add_parser(name)
        p.add_argument("--config", default=str(BEST_JSON))
        p.add_argument("--sizes", nargs="+", default=sizes, choices=["10k", "100k", "full"])
        p.add_argument("--repeats", type=int, default=3)
        p.set_defaults(fn=fn)

    sub.add_parser("plot").set_defaults(fn=plot)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
