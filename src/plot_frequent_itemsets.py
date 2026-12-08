"""Create report-ready Frequent Itemsets figures from the tuning CSV.

Run from the repository root:
    python plot_frequent_itemsets.py

Reads results/frequent_itemsets_sweep.csv and saves PNGs into figures/.
All charts use validation results, never held-out test results.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results/frequent_itemsets_sweep.csv")
FIGURES = Path("figures")
SIZES = ["10k", "100k", "full"]
LABELS = ["10k", "100k", "1M"]

# Original validation runs supplied by Mueez before parameter tuning.
# These values are from the previous default-settings experiments.
ORIGINAL_RECALL = {"10k": 0.2085, "100k": 0.2651, "full": 0.2656}


def read_rows():
    if not RESULTS.is_file():
        raise SystemExit(f"Missing {RESULTS}. Run the tuning and scaling experiments first.")
    with RESULTS.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r["split"] == "validation"]


def value(row, key):
    return float(row[key])


def save(fig, filename):
    FIGURES.mkdir(exist_ok=True, parents=True)
    fig.tight_layout()
    destination = FIGURES / filename
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", destination)


def scaling_lookup(rows):
    scaling = [r for r in rows if r["stage"] == "scaling"]
    return {r["size"]: r for r in scaling}


def original_vs_tuned(rows):
    lookup = scaling_lookup(rows)
    if not all(size in lookup for size in SIZES):
        print("Skipping original vs tuned: run --scale first.")
        return
    original = [ORIGINAL_RECALL[s] for s in SIZES]
    tuned = [value(lookup[s], "recall_mean") for s in SIZES]
    x = np.arange(len(SIZES))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 5))
    a = ax.bar(x - w / 2, original, w, label="Original defaults")
    b = ax.bar(x + w / 2, tuned, w, label="Tuned settings")
    ax.bar_label(a, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(b, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, max(original + tuned) * 1.22)
    ax.set_ylabel("Recall@500")
    ax.set_xlabel("Training playlist dataset size")
    ax.set_title("Frequent Itemsets: original vs tuned recall")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    save(fig, "itemsets_original_vs_tuned.png")


def track_limit_comparison(rows):
    tune = [r for r in rows if r["stage"] == "tune" and r["size"] == "100k"
            and int(r["min_support"]) == 10
            and abs(value(r, "min_confidence") - 0.02) < 1e-9]
    by_limit = {int(r["max_tracks"]): r for r in tune}
    if len(by_limit) < 2:
        print("Skipping track limit comparison: need at least two track limits at support=10/confidence=0.02.")
        return
    limits = sorted(by_limit)
    recalls = [value(by_limit[t], "recall_mean") for t in limits]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    bars = ax.bar([f"{t:,}" for t in limits], recalls)
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in recalls], padding=4)
    ax.set_ylim(0, max(recalls) * 1.22)
    ax.set_ylabel("Recall@500")
    ax.set_xlabel("Maximum number of songs considered")
    ax.set_title("Track limit has a large effect on recall")
    ax.text(0.5, -0.20, "100k validation | min support = 10 | min confidence = 0.02",
            transform=ax.transAxes, ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    save(fig, "itemsets_track_limit_comparison.png")


def accuracy_vs_memory(rows):
    tune = [
        r for r in rows
        if r["stage"] == "tune"
        and r["size"] == "100k"
        and r["peak_rss_mb"].strip()
    ]

    if not tune:
        print("Skipping accuracy vs memory: no memory measurements.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    for limit in sorted({int(r["max_tracks"]) for r in tune}):
        subset = [r for r in tune if int(r["max_tracks"]) == limit]

        ax.scatter(
            [value(r, "peak_rss_mb") for r in subset],
            [value(r, "recall_mean") for r in subset],
            s=65,
            alpha=0.8,
            label=f"{limit:,} tracks",
        )

    best = max(tune, key=lambda r: value(r, "recall_mean"))

    x = value(best, "peak_rss_mb")
    y = value(best, "recall_mean")

    ax.annotate(
        f"Best measured: {y:.4f}\n"
        f"{best['max_tracks']} tracks",
        xy=(x, y),
        xytext=(-150, -45),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->"},
        fontsize=9,
    )

    ax.set_ylim(0, max(value(r, "recall_mean") for r in tune) * 1.2)
    ax.set_xlabel("Peak total-process memory (MB)")
    ax.set_ylabel("Recall@500")
    ax.set_title("Accuracy vs memory across tuning configurations (100k)")
    ax.legend(title="Track limit")
    ax.grid(alpha=0.2)

    save(fig, "itemsets_tuning_tradeoff_clean.png")

def scaling_plots(rows):
    lookup = scaling_lookup(rows)
    if not all(size in lookup for size in SIZES):
        print("Skipping scaling plots: run --scale first.")
        return
    x = np.arange(3)
    plots = [
        ("recall_mean", "Recall@500", "Recall with more training playlists", "itemsets_recall_scaling_clean.png"),
        ("fit_time_s", "Fit time (seconds)", "Model fit time with more training playlists", "itemsets_fit_scaling_clean.png"),
        ("peak_rss_mb", "Peak total-process memory (MB)", "Peak process memory with more training playlists", "itemsets_memory_scaling.png"),
    ]
    for key, ylabel, title, filename in plots:
        ys = [value(lookup[size], key) for size in SIZES]
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.plot(x, ys, marker="o", linewidth=2)
        for i, v in enumerate(ys):
            ax.annotate(f"{v:.4f}" if key == "recall_mean" else f"{v:,.1f}",
                        (i, v), xytext=(0, 10), textcoords="offset points", ha="center")
        ax.set_xticks(x, LABELS)
        ax.set_xlim(-0.2, 2.2)
        ax.set_ylim(0, max(ys) * 1.22)
        ax.set_xlabel("Training playlist dataset size (category axis)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.2)
        save(fig, filename)


def improved_model_scaling(rows):
    selected = [
        r for r in rows
        if r["size"] in ("100k", "full")
        and int(r["min_support"]) == 10
        and abs(value(r, "min_confidence") - 0.02) < 1e-9
        and int(r["max_tracks"]) == 5000
    ]

    lookup = {r["size"]: r for r in selected}

    if not all(s in lookup for s in ("100k", "full")):
        print("Skipping improved scaling: missing 5,000-track results.")
        return

    sizes = ["100k", "full"]
    recalls = [value(lookup[s], "recall_mean") for s in sizes]

    fig, ax = plt.subplots(figsize=(7, 4.8))

    bars = ax.bar(["100k", "1M"], recalls)

    ax.bar_label(
        bars,
        labels=[f"{r:.4f}" for r in recalls],
        padding=4
    )

    ax.set_ylim(0, max(recalls) * 1.2)
    ax.set_ylabel("Recall@500")
    ax.set_xlabel("Training dataset size")
    ax.set_title("Improved Frequent Itemsets: 5,000-track configuration")
    ax.grid(axis="y", alpha=0.2)

    save(fig, "itemsets_improved_scaling.png")

def main():
    rows = read_rows()

    original_vs_tuned(rows)
    track_limit_comparison(rows)
    accuracy_vs_memory(rows)
    scaling_plots(rows)
    improved_model_scaling(rows)

    print("Done. Review PNG files in figures/ before committing.")

if __name__ == "__main__":
    main()
