# Truncated SVD: final results (Lochlan)

Method C of the project (plan.md). This page has what the method does, the configs we
picked and why, the test-split results, the figures, what we learned, the limits, and the
commands to reproduce everything.

**Time and memory:** every time and memory number for the report comes from the final
benchmark (`notebooks/final_benchmark.py`, run by Mueez on one machine for all methods). The
numbers on this page are accuracy only. Any time or memory column in a `results/svd_*.csv`
file is from a dev machine and is marked `timing_note = "dev only, not for the report"`.

## What the method does

Every playlist is a row of 0s and 1s over all songs. Truncated SVD finds the k directions
(themes) that explain the most of this matrix, such as a mood, a genre, or an era. To fill in
a playlist, we project it onto those k themes and back, which gives every song a score for how
well it fits the playlist's mix of themes. The 500 highest-scoring songs not already in the
playlist are the recommendations.

* **idf weighting.** Before the SVD, each song's column is scaled by log(N / number of
  playlists with that song), so a handful of huge hits don't take over the first themes.
  The counts come from the training matrix only, so hidden songs never affect them.
* **How the SVD is found.** The power method from class (M4D 7.4) repeatedly multiplies by
  A^T A to find one theme at a time. For the big runs we use scipy's `eigsh` (ARPACK), which
  finds the same eigenvectors of A^T A, also by only multiplying by A and A^T. It just
  converges faster. In our dev runs the power method gave the same recall, but it was several
  times slower, and the gap grew with the data size. So the power method is the
  from-class version and the check, and `eigsh` is what the final runs use.
* **kNN in SVD space (side result, Jeff's idea).** Each training playlist becomes k numbers
  (its coordinates on the k themes, scaled by how strong each theme is). For a query we find
  the 200 training playlists pointing in the most similar direction (cosine similarity, brute
  force over every playlist), and each of their songs gets a vote equal to that playlist's
  similarity. This is the same voting as the MinHash method, but the neighbors come from the
  SVD instead of from MinHash buckets.

## Final configs and why (all picked on the validation split)

| name | config | why |
|---|---|---|
| `svd` (final) | idf, k = 256, scipy `eigsh`, float32 | idf beat no weighting and idf + rescale at every k (figure 1). Recall was still rising at k = 512, but k = 256 is the largest k that fits in memory at 1M playlists on an 8 GB machine. float32 gives the same recall as float64 (0.531571 both ways at 100k) at half the memory. |
| `svd_knn` (side result) | idf, k = 64, 200 neighbors, cosine, votes = similarity | At every k, 200 neighbors was the best number (from 50, 100, 200, 500, 1000). At k = 64, kNN beats plain SVD at the same k by +0.020 recall, and the paired 95% CI excludes 0. It is a cheap variant: a quarter of the dimensions of the final `svd`. |

Validation, 100k playlists, kNN (200 neighbors) minus plain SVD at the same k, per query
(paired bootstrap, 1,000 queries):

| k | plain | kNN | difference (95% CI) | kNN better / worse | lists sharing < half their songs |
|---|---|---|---|---|---|
| 32 | 0.428 | 0.481 | +0.053 (+0.043, +0.063) | 394 / 178 | 23.7% |
| 64 | 0.472 | 0.493 | +0.020 (+0.012, +0.030) | 302 / 225 | 15.5% |
| 128 | 0.506 | 0.513 | +0.008 (−0.001, +0.016) | 259 / 249 | 12.8% |
| 256 | 0.532 | 0.520 | −0.011 (−0.020, −0.002) | 223 / 304 | 14.0% |

The full sweep (k = 32 to 256, 50 to 1000 neighbors) is in `results/svd_knn_tune.csv`.

## Test-split results (scored once per config, accuracy only)

1,000 test playlists, 20% of each playlist's songs hidden, 500 recommendations
(plan.md section 2). Recall@500 with 95% bootstrap CI.

| playlists | `svd` Recall@500 | NDCG@500 | `svd_knn` Recall@500 | NDCG@500 | `svd_knn` short lists |
|---|---|---|---|---|---|
| 10k | 0.451 (0.433–0.470) | 0.248 | 0.434 (0.417–0.452) | 0.213 | 1.7% |
| 100k | 0.531 (0.512–0.549) | 0.283 | 0.490 (0.472–0.507) | 0.247 | 0.3% |
| 1M | 0.536 (0.518–0.554) | 0.283 | 0.522 (0.505–0.539) | 0.273 | 0.2% |

"Short lists" are the share of queries that got fewer than 500 songs. Plain SVD never runs
short. kNN does when a playlist is empty after the rare-song filter (17 test playlists at 10k),
since an empty playlist has no neighbors. Raw rows: `results/svd_final_test.csv`.

Index size was not measured for SVD or itemsets, so the report leaves index size out and
compares memory with peak memory added only.

## Figures

**Figure 1.** Recall vs k at 100k playlists (validation), for each weighting and for kNN.

![Recall vs k, 100k](../figures/svd_recall_vs_k_100k.png)

**Figure 2.** Recall vs k at 1M playlists (validation, idf). Only k = 128 and 256 fit in memory.

![Recall vs k, 1M](../figures/svd_recall_vs_k_full.png)

**Figure 3.** kNN (200 neighbors) minus plain SVD at the same k, per query, with a paired 95%
bootstrap CI (validation, 100k). Above the line, kNN wins.

![kNN gain vs k](../figures/svd_knn_gain_vs_k.png)

**Figure 4.** Test Recall@500 by playlist length at 1M playlists, both final configs. The four
groups split the 1,000 test playlists into quarters by length (244 to 254 playlists each).

![Recall by playlist length](../figures/svd_recall_by_length_1m.png)

**Figure 5.** How popular the songs are: the held-out songs of the 1,000 test playlists (the
truth) vs the 500 songs recommended for each playlist, at 1M playlists. Popularity is how many
training playlists have the song.

![Popularity of recommended songs](../figures/svd_popularity_1m.png)

**Figure 6.** Elbow plot: the share of the matrix (||A||_F^2) the top k directions keep, on
the real 10k 0/1 training matrix (M4D 7.2, L11 elbow method). There's no clear elbow on the
real data, so k was picked by validation recall.

![Elbow plot, real data](../figures/svd_elbow.png)

**Report version of figure 1** (`figures/svd_recall_vs_k_simple.png`, Figure 3 in the final
report). Same data as figure 1, simplified: no idf + rescale line, distinct colors, and a star
on the final config (idf, k = 256). Made by `python -m notebooks.svd_recall_vs_k_simple`.

![Recall vs k, report version](../figures/svd_recall_vs_k_simple.png)

**Popularity of recovered songs, all three methods** (`figures/ethics_popularity_full.png`,
Figure 6 in the final report). Share of hidden songs each method gets back, by how many
training playlists have the song, for MinHash, itemsets, and SVD at 1M playlists on the test
split. Accuracy only. 3.6% of hidden songs are below the 5-playlist filter, so no method can
get them, and they are left out of the bars.

| popularity | 5–99 | 100–999 | 1,000–9,999 | 10,000+ |
|---|---|---|---|---|
| MinHash/LSH | 0.250 | 0.383 | 0.683 | 0.878 |
| Frequent itemsets | 0.000 | 0.000 | 0.566 | 0.914 |
| Truncated SVD | 0.037 | 0.347 | 0.753 | 0.864 |

The MinHash and itemsets recommendations were regenerated with the final benchmark configs,
and their recall matches the benchmark (0.5561 and 0.3761). Made by
`python -m notebooks.ethics_popularity`.

![Recovered share by popularity](../figures/ethics_popularity_full.png)

Cost figures (fit time, query time, and memory vs data size) will come from the final
benchmark, next to the other methods.

## Main findings

1. **idf weighting helps at every k, and rescaling does not.** At 100k it adds +0.02 to
   +0.05 recall over plain 0/1 (figure 1).
2. **Recall keeps rising with k, with no clear elbow.** At 100k it goes from 0.374 at k = 16
   to 0.551 at k = 512. Memory capped us, not the data: k = 256 is the largest that fits at 1M.
3. **kNN in SVD space helps when k is small and hurts when k is large.** With few themes, the
   projection q V_k V_k^T is too blurry to rank songs, but it is still good enough to find
   similar playlists, and those playlists' real songs fill in the detail. With many themes,
   the projection is already detailed, and keeping only 200 neighbors throws information away.
   Even where kNN wins, it mostly re-ranks the same songs: only 15% of queries at k = 64 have
   less than half their list in common with plain SVD.
4. **More playlists help kNN more than plain SVD.** On the test split, from 100k to 1M
   playlists, plain SVD goes from 0.531 to 0.536, and kNN goes from 0.490 to 0.522, so the gap
   between them shrinks from 0.041 to 0.014. More playlists mean closer neighbors to vote from.
   kNN (k = 64) still does not beat the final plain SVD (k = 256) at any size.
5. **SVD under-recommends rare songs (figure 5, for the ethics section).** Songs in fewer than
   100 training playlists are 17.9% of the held-out songs but only 2.1% of plain SVD's
   recommendations (6.2% for kNN). Both over-recommend songs in 1,000 to 9,999 playlists
   (58.6% and 51.7% of recommendations vs 41.2% of held-out songs). Neither over-recommends
   the biggest hits (10,000+ playlists: 13.7% and 14.1% vs 15.1%), which is probably the idf
   weighting at work. Median popularity: held-out 1,531 playlists, plain SVD 2,404, kNN 2,058.
   So the bias is against the long tail rather than toward the top hits. Our guess (not
   tested) is that kNN is less biased because it copies songs from real playlists instead of
   from smoothed themes.
6. **Playlist length matters less than expected (figure 4).** Recall is highest for
   53 to 95 songs (0.589 for plain SVD) and lower for the shortest (10 to 28: 0.502) and the
   longest (96 to 245: 0.514) quarters. Likely reasons (not tested): short playlists give
   less to go on, and long ones have more hidden songs to find in a fixed list of 500. Plain and kNN overlap in every group.

## Limits

* **Recall was still rising at the biggest k we could run.** We did not find the best k. The
  cap was memory: k = 512 at 1M did not fit on our dev machines, so compute set the limit, not
  the method.
* k, the weighting, and the number of neighbors were tuned at 100k and then used at 1M. kNN
  might want more neighbors at 1M, where there are more good ones to pick from.
* One split, one seed (2026). The CIs cover which test playlists were drawn, not other splits.
* The test and validation playlists all come from the first 10k rows (plan.md section 2), so
  they are the same playlists at every size.
* A query playlist that is empty after the rare-song filter gets 500 arbitrary zero-score songs
  from plain SVD and nothing from kNN. Both are counted as misses.
* In kNN, a query's own training row (its visible songs only) counts as one of its 200
  neighbors. It adds no votes, since all its songs are already in the query, so this costs at
  most 1 of the 200 slots.
* Popularity (figure 5) compares 500 recommendations per playlist with only that playlist's
  hidden songs, so long playlists add more held-out songs than short ones. Songs in fewer than
  5 training playlists are dropped by the rare-song filter and can never be recommended, which
  explains part of the gap in the 0 to 9 group. Shares are counts, with no CI.
* Figure 4 compares the two configs group by group with unpaired CIs. Each group has about
  250 playlists, so only big differences would show.

## Changes outside the SVD files (for James to review)

* `src/run_experiment.py`: every result row now has a `frac_short_lists` column (the share of
  queries with fewer than k songs), for **every method**, not just SVD. If only kNN rows had
  it, the final benchmark would stop with "has columns this row lacks" on the first row after
  an `svd_knn` row, because all methods share one CSV. Old CSVs are widened by the existing
  `_widen_csv_header`.
* `src/run_experiment.py`: new method name `svd_knn` (the SVD class with `--svd-neighbors`),
  so its rows never mix with plain `svd`. `--svd-neighbors` is refused with `--method svd`
  and required with `--method svd_knn`.
* `notebooks/final_benchmark.py`: the `TODO(Lochlan)` is resolved. `svd` now uses
  `--svd-dtype float32`, and `svd_knn` is a new entry, added to `METHOD_ORDER`.
* `notebooks/plot_style.py`: color, label, and marker for `svd_knn` (Okabe-Ito reddish
  purple, "SVD + kNN", "<").

## Reproduce

From the repo root with the venv active (README section 1), after `python -m src.data_prep`
and `python -m src.split`:

```bash
# Validation: weighting and k sweep (results/svd_tune.csv)
python -m notebooks.svd_experiments tune --dtype float32
python -m notebooks.svd_experiments tune --size full --ranks 128 256 --weightings idf --ncv 320 --dtype float32

# Validation: kNN sweep and the paired comparison with plain SVD (results/svd_knn_tune.csv)
python -m notebooks.svd_experiments knn-tune

# Test split, accuracy only, each config scored once (results/svd_final_test.csv)
python -m notebooks.svd_experiments final --sizes 10k 100k
python -m notebooks.svd_experiments final --sizes full   # close other apps on an 8 GB machine

# Recall figures (figures/svd_recall_vs_k_*.png)
python -m notebooks.svd_experiments plot

# Figures 3 to 5: save the 1M test recommendations (results/recs/, gitignored; scores go to
# results/svd_recs_check.csv and match svd_final_test.csv), then draw
python -m notebooks.svd_experiments recs --size full
python -m notebooks.svd_experiments extra-plots

# Figure 6, elbow plot (also checks the power method against scipy at 10k)
python -m notebooks.svd_rank_check

# One single run, e.g. the kNN config on the 100k validation split
python -m src.run_experiment --method svd_knn --size 100k --rank 64 --svd-method scipy \
    --svd-weighting idf --svd-dtype float32 --svd-neighbors 200 \
    --split-path data/processed/split_val.npz --results-csv results/scratch.csv
```

Recall numbers reproduce exactly on any machine. Time and memory: see the final benchmark.
