# SVD status (Lochlan) — draft, not final

Last updated 2026-12-07. Everything here was run in a cloud sandbox (Linux, 2 cores, 7 GB RAM),
not on a team machine. Recall numbers should reproduce exactly on any machine (seed 2026).
Times and memory will not, so the official timings still need a rerun on whatever machine
the team picks for all three methods.

## What the code does now

* `weighting="idf"`: scale song j by log(N / playlists with j), counts from `X_train` only.
* `method="scipy"` is `eigsh` on A^T A (same fact as the power method), not `svds`.
  `svds` also builds A V and a dense SVD of it, which ran out of memory at 1M.
* `ncv` caps ARPACK's working vectors (default 2k + 1). 320 for k = 256 gave identical
  results and less memory.
* `dtype="float32"` halves SVD memory with identical recall to float64 (validation, k = 256:
  0.531571 at 100k and 0.542696 at 1M both ways). At 1M it fit in 514 s vs 741 s and added
  2.5 GB vs 4.5 GB, about 4.3 GB total for the process. Use it on an 8 GB laptop.
* `--measure-memory` in the runner adds `peak_mem_mb`: memory added during fit + recommend,
  sampled every 10 ms. Data loading is not counted.
* `notebooks/svd_experiments.py` runs every SVD experiment (tune, scale, power, plot).

## Results so far

Validation split, Recall@500, idf unless noted (`results/svd_tune.csv`):

| size | k=16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| 100k, none | 0.351 | 0.410 | 0.443 | 0.467 | 0.482 | |
| 100k, idf | 0.374 | 0.428 | 0.473 | 0.506 | 0.532 | 0.551 |
| 100k, idf+rescale | 0.365 | 0.420 | 0.467 | 0.501 | 0.526 | |
| 1M, idf | | | | 0.512 | 0.543 | did not fit in 7 GB |

Picked: idf, k = 256. Test split, scored once (`results/svd_scale.csv`, median of 3 runs):

| size | Recall@500 (95% CI) | NDCG@500 | fit | query | peak mem added |
|---|---|---|---|---|---|
| 10k | 0.451 (0.433–0.470) | 0.248 | 16 s | 0.7 ms | 169 MB |
| 100k | 0.531 (0.512–0.549) | 0.283 | 137 s | 5 ms | 0.9 GB |
| 1M | 0.536 (0.518–0.554) | 0.283 | 754 s | 59 ms | 4.5 GB |

Power method vs eigsh, idf k = 256, validation (`results/svd_power.csv`): same recall,
3.8x slower at 10k (64 s vs 17 s), 7.6x slower at 100k (1011 s vs 132 s).

## Still to do (SVD)

1. Rerun on my laptop and check recall matches the tables above. 1M needs `--svd-dtype float32`.
2. Official timings on the team's timing machine (see below).
3. Maybe better scores, tuned on the validation split only. Options, not decided:
   * Jeff's suggestion: brute-force nearest neighbors in the k-dim SVD space, vote their songs.
   * Bigger k (still rising at 512, needs more RAM).
   * Other weightings (row normalization, a power on idf).
   * Frequent Directions sketch vs exact SVD.

## Timing all three methods on one machine

Not agreed yet. James may run it. It should be one command over the final configs of all
three methods at 10k, 100k, 1M on the test split with `--measure-memory`, each run in its own
process, 3 repeats. Needs James's and Mueez's final configs first.
