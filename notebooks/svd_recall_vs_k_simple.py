"""Simplified SVD recall-vs-k figure for the report (validation, 100k playlists).

    python -m notebooks.svd_recall_vs_k_simple

Three lines with distinct colors (no weighting gray, idf orange, idf + kNN indigo), shaded 95%
CI bands, direct labels instead of a legend, and a star on the final config (idf, k = 256).
idf + rescale is left out (it tracked idf but never beat it; said in the caption).
Reads results/svd_tune.csv and results/svd_knn_tune.csv, writes
figures/svd_recall_vs_k_simple.png. Accuracy only.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path("results")
OUT = Path("figures/svd_recall_vs_k_simple.png")


def load(size="100k"):
    t = pd.read_csv(RESULTS / "svd_tune.csv")
    p = t["params"].map(json.loads)
    t["rank"] = p.map(lambda x: x["rank"])
    t["w"] = p.map(lambda x: "none" if x.get("weighting", "none") == "none"
                   else "idf+rescale" if x.get("rescale") else "idf")
    t = t[(t["size"] == size) & (t["split"] == "split_val.npz")]
    t = t.drop_duplicates(["rank", "w"], keep="last")
    k = pd.read_csv(RESULTS / "svd_knn_tune.csv")
    k = k[(k["size"] == size) & (k["neighbors"] == 200)].drop_duplicates("rank", keep="last")
    return t, k


def main():
    t, k = load()
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    series = [(t[t.w == "none"], "#8C8C8C", "o", "--"),
              (t[t.w == "idf"], "#D55E00", "o", "-"),
              (k, "#332288", "s", "-")]
    for d, color, marker, ls in series:
        d = d.sort_values("rank")
        ax.fill_between(d["rank"], d["recall_ci_low"], d["recall_ci_high"], color=color,
                        alpha=0.13, lw=0)
        ax.plot(d["rank"], d["recall_mean"], color=color, marker=marker, ls=ls, lw=2.4, ms=6)

    def last(d):
        d = d.sort_values("rank")
        return d["rank"].iloc[-1], d["recall_mean"].iloc[-1]

    def first(d):
        d = d.sort_values("rank")
        return d["rank"].iloc[0], d["recall_mean"].iloc[0]

    ax.annotate("idf weighting", last(t[t.w == "idf"]), xytext=(6, 0),
                textcoords="offset points", va="center", color="#D55E00", fontweight="bold")
    ax.annotate("no weighting", last(t[t.w == "none"]), xytext=(8, -4),
                textcoords="offset points", va="center", color="#6E6E6E", fontweight="bold")
    ax.annotate("idf + kNN", first(k), xytext=(-4, 12), textcoords="offset points",
                color="#332288", fontweight="bold")
    final = t[(t.w == "idf") & (t["rank"] == 256)]["recall_mean"].iloc[0]
    ax.plot([256], [final], marker="*", ms=17, color="#D55E00", mec="black", mew=0.8,
            zorder=5)
    ax.annotate("final (k = 256)", (256, final), xytext=(-18, 18),
                textcoords="offset points", ha="right", fontsize=11,
                arrowprops=dict(arrowstyle="-", color="black", lw=0.8))
    ks = [16, 32, 64, 128, 256, 512]
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(x) for x in ks])
    ax.minorticks_off()
    ax.set_xlim(13, 800)
    ax.set_xlabel("number of SVD dimensions k")
    ax.set_ylabel("Recall@500 (validation)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
