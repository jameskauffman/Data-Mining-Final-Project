# SVD status (Lochlan)

Last updated 2026-12-07. **Final results, configs, findings, and reproduce commands are in
`docs/svd_results.md`.** This page is the dev log behind them.

**Every time and memory number on this page is dev only, not for the report.** They come from
a cloud sandbox (Linux, 2 cores, 7 GB RAM) and Lochlan's laptop, not from the shared benchmark
machine. The report's time and memory numbers come only from `notebooks/final_benchmark.py`
(run by Mueez). The CSVs that hold dev timings have a `timing_note` column that says so.
Recall numbers reproduce exactly on any machine (seed 2026).

## What the code does now

* `weighting="idf"`: scale song j by log(N / playlists with j), counts from `X_train` only.
* `method="scipy"` is `eigsh` on A^T A (same fact as the power method), not `svds`.
  `svds` also builds A V and a dense SVD of it, which ran out of memory at 1M.
* `ncv` caps ARPACK's working vectors (default 2k + 1). 320 for k = 256 gave identical results.
* `dtype="float32"` gives identical recall to float64 (validation, k = 256: 0.531571 at 100k
  and 0.542696 at 1M both ways) with half the memory. Use it on an 8 GB laptop.
* `neighbors=m` (runner: `--method svd_knn --svd-neighbors m`): kNN in SVD space. Brute-force
  cosine neighbors among the training playlists' rows of U_k S_k, then similarity-weighted
  votes. Added 2026-12-07.
* `--measure-memory` in the runner adds `peak_mem_mb`. Dev only unless it comes from the
  final benchmark.
* `notebooks/svd_experiments.py` runs every SVD experiment: tune, knn-tune, final, scale,
  power, plot.

## Accuracy results (fine to report)

Validation split, Recall@500, idf unless noted (`results/svd_tune.csv`):

| size | k=16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| 100k, none | 0.351 | 0.410 | 0.443 | 0.467 | 0.482 | |
| 100k, idf | 0.374 | 0.428 | 0.473 | 0.506 | 0.532 | 0.551 |
| 100k, idf+rescale | 0.365 | 0.420 | 0.467 | 0.501 | 0.526 | |
| 1M, idf | | | | 0.512 | 0.543 | did not fit |

kNN sweep and paired comparison: `results/svd_knn_tune.csv`. Test split, both final configs:
`results/svd_final_test.csv`. Both are summarized in `docs/svd_results.md`.

Laptop check (2026-12-07): the 100k validation run at k = 256 reproduced 0.531571 exactly.

## Dev-only timing runs (not for the report)

* `results/svd_scale.csv`: test split, idf k = 256, 3 repeats at 10k / 100k / 1M, cloud
  sandbox. Its recall (0.451 / 0.531 / 0.536) matches the laptop's test runs at 10k and 100k.
* `results/svd_power.csv`: power method vs `eigsh`, cloud sandbox. Same recall, and the power
  method was several times slower, with the gap growing with data size. Only this qualitative
  sentence goes in the report.
* `results/svd_knn_memory.csv`, `results/laptop_check.csv`: laptop runs used to check that the
  kNN embedding fits in memory before the 1M runs.
* The old synthetic elbow (20 themes + 200 popular songs) was made by code that was never
  committed. It was replaced on 2026-12-07 by an elbow on the 6-theme `theme_playlists()`
  generator from the tests (`python -m notebooks.svd_experiments synthetic-elbow`).
* The two cost figures (`svd_cost_vs_size.png`, `svd_power_vs_scipy.png`) were deleted on
  2026-12-07 so they can't end up in the report. Cost figures will come from the final benchmark.

## Still to do (SVD)

1. Final benchmark (Mueez): includes `svd` and `svd_knn`, configs in
   `notebooks/final_benchmark.py`.
2. James to review the shared runner changes listed in `docs/svd_results.md`.
