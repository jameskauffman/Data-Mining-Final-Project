# Plan to finish MinHash/LSH and the shared timing runs (James)

Written 2026-12-07. Final report is due **Dec 8, 11:59pm** (plan.md T23), so the order in
section 6 matters. This file adds tasks M0 to M8 to plan.md section 7. Owners use the same
tags: **[GH]** = Copilot implements, **[CC]** = Claude Code implements or reviews,
**[team]** = needs a teammate.

## 1. Where things stand

* MinHash/LSH works (T6 reference, T7 fast path). On the 100k validation split the default
  banding 32x4 scores Recall@500 0.080; 64x2 gives 0.462 and 128x1 gives 0.492. Nothing has
  been tuned at 10k or 1M, and nothing has been scored on the test split.
* Memory has only been measured from outside the runner. There is no `index_size_mb` in any
  results file, and there is no `bench.py` (T10 was never done).
* The sanity experiment in plan.md 6A (LSH neighbors vs exact Jaccard neighbors) is not done.
* Lochlan's branch `lochlan/svd-draft` already adds `--measure-memory` (psutil RSS sampled
  every 10 ms during fit + recommend) to `src/run_experiment.py`. It is not merged. Every
  task below that touches the runner builds on it, so it has to be merged first (M0).
* Machine for the official timing runs: James's laptop (Windows 11, 16 logical CPUs, 15.7 GB
  RAM). Every method's final timing must come from this one machine (Lochlan's numbers came
  from a 2-core cloud box, so they are not comparable).

## 2. Library rule

The professor asked for standard libraries where possible. Everything below uses only what is
already in `requirements.txt` or the Python standard library. No new dependencies.

| Need | Use | Why |
|---|---|---|
| Wall time | `time.perf_counter` (stdlib) | Highest-resolution clock, not affected by clock changes |
| Peak memory | `psutil` RSS sampler from Lochlan's branch (already pinned) | Counts numpy and scipy memory, which is most of it |
| Memory cross-check | `tracemalloc` (stdlib) | numpy reports its allocations to it, so it gives a second, independent peak. It slows Python loops down, so it is never on during a timed run |
| Machine info | `platform`, `os.cpu_count` (stdlib), `psutil.virtual_memory` | So every row says where it was measured |
| Separate process per timed run | `subprocess` (stdlib) | Memory from one run cannot leak into the next |
| Exact Jaccard neighbors | scipy sparse products | No sklearn needed |
| Plots | matplotlib (already agreed for Lochlan's plots) | No seaborn or plotly |
| Not used | `datasketch`, sklearn, seaborn | Would be new dependencies |

## 3. Tuning plan (validation split only, up to 1M)

All tuning uses `data/processed/split_val.npz`. The test split is scored only once per size,
after the config is picked (plan.md T16). Validation rows are in the first 10k, so the same
1,000 validation playlists are used at 10k, 100k, and 1M.

**Grid.** Signatures depend only on `n_hashes`, so they are computed once per `n_hashes` and
size; only the bucket tables are rebuilt for each banding, and `max_candidates` and
`weight_power` only change the query step. This makes a big grid cheap.

| Knob | Values | Changes |
|---|---|---|
| `n_hashes` | 64, 128, 256 | signatures (fit) |
| `rows` (bands = n_hashes // rows) | 1, 2, 3, 4 | bucket tables (fit) |
| `max_candidates` | 250, 1000, 4000, 0 (0 = no cap) | query only |
| `weight_power` p (vote = est. Jaccard ** p) | 1, 2 | query only |

That is 3 x 4 x 4 x 2 = 96 configs per size, but only 3 signature passes and 12 table builds.

**Sizes.** Run the full grid at 10k and 100k (minutes). Run the full grid at 1M too, in the
background, ordered so the configs most likely to win run first (n_hashes 128, then 256, then
64; rows 1 and 2 before 3 and 4). Every config writes its row as soon as it finishes and the
script skips configs already in the CSV, so a crash or a deadline still leaves usable results.

**Picking rule (decide now, before looking).** Pick the config with the highest validation
Recall@500 **at 1M**. If another config is within 0.005 recall, prefer the one with lower mean
query time. The scaling study (T17) uses that one config at all three sizes. The per-size
best is reported as a second, smaller table, so the report can say whether the best setting
moves with data size.

**Rough cost (estimated from the 100k runs times 10, not measured):** 1M signatures for 128
hashes about 1 minute and 0.5 GB; 128x1 bucket tables about 1.5 GB; 256 hashes about double.
Fits in 15.7 GB. The slow part at 1M is `max_candidates = 0`, which may take several minutes
per config.

## 4. Measurements every timed run records

From `src.run_experiment`, one fresh process per run, test split, 3 repeats, report the median:

* `fit_time_s`, `mean_query_time_s` (existing)
* `peak_mem_mb`: RSS added during fit + recommend, data loading excluded (Lochlan's flag)
* `index_size_mb`: size of what the method keeps after fit (new; MinHash already has
  `index_size_mb()`, other methods get the column left empty unless their owner adds one)
* `machine`: OS, CPU count, RAM (new)
* `extra`: JSON of method-specific stats (new; for MinHash: mean and median candidates per
  query, fraction of queries with no candidates)
* Recall@500, R-precision, NDCG@500, hit rate, each with bootstrap 95% CI (existing)
* Separately, one run per size with `--trace-malloc` for the stdlib memory cross-check

## 5. Tasks

### M0 [team] Merge Lochlan's runner changes first (done 2026-12-07)

Merged `lochlan/svd-draft` into main locally (not pushed yet), with no code conflicts. 80 of 81
tests pass. `test_peak_rss_added_mb_sees_a_big_allocation` fails about half the time on
Windows: the sampler waits 10 ms, but Windows sleeps in about 15 ms steps, and the test's
50 MB array is freed after about 30 ms, so the sampler sometimes misses it. Holding the array
for 50 ms gave 50 MB in 5 of 5 tries. Real fit and recommend steps last seconds, so the
measurement itself is fine; only spikes shorter than about 15 ms can be missed, and the
`tracemalloc` cross-check covers those. The test fix is item 7 of M1.

### M1 [GH] Runner additions (`src/run_experiment.py`)

1. Split `run_once` into two helpers without changing its output:
   * `prepare_run(size, split_path, processed_dir, min_track_count)` returns a small
     dataclass `PreparedRun(X_train, queries, split, kept, n_rows, n_tracks)`. It does
     load, `check_split_fits`, `build_train`, `del X`, `assert_no_leakage`,
     `filter_rare_tracks`, `build_queries`, in that order.
   * `score_recommendations(recs, prep, k, seed)` runs `assert_valid_recommendations` and
     `summarize` and returns the metric dict.
   * `run_once` calls both. A test checks `run_once` gives the same metrics as before on the
     test fixture.
2. New columns on every row: `index_size_mb` (`recommender.index_size_mb()` if the method
   has it, else empty), `machine` (`platform.system()`, `platform.machine()`,
   `os.cpu_count()`, total RAM in GB from psutil), `extra` (`json.dumps` of
   `getattr(recommender, "extra_stats", {})`, sorted keys). Because the header changes, new
   runs go to new CSV files; `results/runs.csv` and `results/runs_with_memory.csv` stay as
   they are.
3. `--save-recs PATH`: save the `(n_queries, k)` recommendation array as int32 `.npy`. Add
   `results/recs/` to `.gitignore`.
4. `--trace-malloc`: wrap fit + recommend in `tracemalloc.start()` / `get_traced_memory()`
   and add `tracemalloc_peak_mb`. Help text says not to use it for timed runs.
5. MinHash options: `--weight-power` (float, default 1.0) passed into params only when not
   1.0 (so old param strings stay the same), and `--max-candidates 0` means no cap.
6. Tests for each new function and flag, using the small fixture data.
7. In `tests/test_run_experiment.py`, make `test_peak_rss_added_mb_sees_a_big_allocation`
   keep the array alive for 50 ms (`time.sleep(0.05)` before returning) so it passes on
   Windows every time. Do not change `peak_rss_added_mb` itself.

### M2 [GH] MinHash knobs (`src/minhash_lsh.py`)

1. `weight_power` argument on `MinHashLSHRecommender.__init__` (default 1.0). In
   `recommend`, the vote is `weights ** self.weight_power`. Test: p = 1 gives exactly the
   old recommendations.
2. `max_candidates` of `None` or `0` means keep every bucket-mate. Test.
3. Store the indexed rows at fit (`self.indexed_rows`). Add
   `MinHashLSHFastRecommender.set_banding(bands, rows)`, which checks
   `bands * rows <= n_hashes` and rebuilds only the bucket tables from the existing
   signatures. Test: `fit` at 128x1 then `set_banding(64, 2)` gives exactly the same
   recommendations as a fresh fit at 64x2.
4. `extra_stats` attribute filled by `recommend`: `mean_candidates`, `median_candidates`
   (bucket-mates before the cap), `frac_no_candidates`. Test on the fixture.
5. Do not change the hash family, tie-breaking, or -1 padding. The T7 equality test must
   still pass.

### M3 [GH] MinHash experiment script (`notebooks/minhash_experiments.py`)

Same style as Lochlan's `notebooks/svd_experiments.py`. Subcommands:

* `tune --size {10k,100k,full}`: in one process, `prepare_run` once on the validation split,
  then loop the grid in section 3 in the order given there. For each `n_hashes`, fit once
  (time it), then `set_banding` for each `rows` (time it; reported fit time = signature time
  + table time), then set `max_candidates` and `weight_power` and call `recommend` (time it),
  then `score_recommendations`. Append one row per config to `results/minhash_tune.csv`
  right away. Skip configs already in the CSV. No memory measurement here (in-process).
* `best`: print the top 10 configs per size from `minhash_tune.csv`, and the pick by the
  rule in section 3. It does not write the final choice; Claude Code reviews and writes it
  (M7).
* `scale --config results/minhash_best.json`: for sizes 10k, 100k, full and 3 repeats, run
  `python -m src.run_experiment --method minhash_lsh ... --split-path
  data/processed/split.npz --measure-memory` in a new process each time, writing to
  `results/minhash_scale.csv`. The first repeat at each size also passes `--save-recs
  results/recs/minhash_<size>.npy`. Then one `--trace-malloc` run per size to
  `results/minhash_tracemalloc.csv`.
* `ablation`: the picked config with `--min-track-count 0` at 100k and full, test split, one
  run each, to `results/minhash_ablation.csv`.
* `plot`: makes figures F1 to F5 (section 7).

### M4 [CC] LSH sanity check and exact-neighbor upper bound

Claude Code writes this, because it is evaluation logic.

* `src/exact_knn.py`: `ExactJaccardKNNRecommender(n_neighbors, weight_power)`. Exact
  Jaccard from sparse products in query batches (intersection = Q X^T, union = |q| + |x| -
  intersection), top `n_neighbors` playlists, same voting as MinHash. Same Recommender
  interface, registered in the runner as `exact_knn`. This answers the research question
  "do cheap sketches keep up" directly: it is what MinHash would score with perfect
  neighbors.
* `notebooks/minhash_sanity.py`: on the validation queries at 10k, 100k, and 1M, LSH
  neighbor recall@N (what fraction of the true top-N Jaccard neighbors LSH finds) for the
  tuning bandings; and the Jaccard values of each query's true top-50 neighbors, saved to
  `results/minhash_neighbor_jaccard.npz` for figure F1.
* Tests: exact Jaccard matches `exact_jaccard` in `minhash_lsh.py` on the fixture; no query
  track recommended; no hidden track in training.
* Done 2026-12-07. Exact Jaccard comes from an inverted index (track -> playlists) and
  `np.bincount`, not from Q X^T, which is the same number but uses far less memory. The
  voting is inherited from `MinHashLSHRecommender`, so only the neighbor step differs.
  `minhash_sanity knn-tune` tunes `n_neighbors` (25 to 1000) x p (1, 2) on validation, and
  `knn-best` writes `results/exact_knn_best.json` with the same picking rule as MinHash,
  which `final_benchmark.py` reads.

### M5 [GH] One timing run for all methods (`notebooks/final_benchmark.py`)

Lochlan's status note asks for this. Run on James's laptop only.

* A `FINAL_CONFIGS` dict at the top, one entry per method: `random`, `popularity`,
  `minhash_lsh` (from `results/minhash_best.json`), `exact_knn` (if M4 is done),
  `frequent_itemsets` (Mueez's final settings), `svd` (Lochlan's: scipy, idf, k = 256,
  ncv 320; float32 if 1M does not fit). Leave TODO comments where a teammate must confirm.
* `run`: for every method, size (10k, 100k, full), and 3 repeats, one fresh
  `src.run_experiment` process with `--measure-memory`, test split, to
  `results/final_benchmark.csv`. Same order of methods every repeat. Print progress. Skip
  rows already present so it can resume.
* `summary`: median fit time, query time, peak memory per method and size, plus the metrics
  with CI (identical across repeats), to `results/final_table.csv` and a markdown table in
  `results/final_table.md` for the report.
* Expected run time: about 1.5 to 2 hours, most of it SVD at 1M. Start it in the background.

### M6 [GH] Cross-method figures (`notebooks/final_plots.py`)

Figures F6 to F9 (section 7) from `results/final_benchmark.csv`. A shared
`notebooks/plot_style.py` holds one fixed color per method so every figure matches.

### M7 [CC] Review, pick the config, write the tuning note

* Review M1, M2, M3, M5, M6 with the CLAUDE.md checklist (leakage, interface, CSR, seed
  2026, tests pass, no new dependencies).
* Read `minhash_tune.csv`, apply the picking rule, write `results/minhash_best.json` and a
  short note `docs/minhash_tuning_note.md` (T16) saying why.
* Spot-check one 1M run by hand against the CSV.

### M8 [CC] MinHash failure analysis (MinHash part of T20)

From the saved recommendations: Recall@500 by query length bin (10-19, 20-49, 50-99, 100+
tracks) and by hidden-track popularity bin (training playlist count), for MinHash, SVD, and
itemsets side by side if their recs are saved. Figure F10. A few paragraphs for the report:
where MinHash wins, where it breaks, and why (no candidates for unusual playlists, popular
tracks dominating votes).

## 6. Order (deadline Dec 8, 11:59pm)

1. M0 merge (today).
2. Copilot: M1 and M2 together (they are small), then Claude Code reviews.
3. Copilot: M3. Start `tune` at 10k and 100k, then `tune --size full` in the background.
4. Claude Code: M4 while the 1M tune runs.
5. Claude Code: M7 picks the config once the 1M tune has its first rows for 128 and 256
   hashes. Then `scale` and `ablation`.
6. Copilot: M5 and M6 while `scale` runs. Then `final_benchmark.py run` in the background
   (needs Mueez's and Lochlan's final configs).
7. Claude Code: M8, then report text.

If time runs short, cut in this order: the `ablation` run at 1M, `n_hashes = 64` at 1M, the
`tracemalloc` cross-check, M8's cross-method comparison. Do not cut test-split scaling runs
or the shared timing run.

## 7. Figures (matplotlib, PNG at 150 dpi, in `figures/`)

| ID | File | What it shows | Made by |
|---|---|---|---|
| F1 | `minhash_s_curve.png` | Probability two playlists become candidates vs their Jaccard, one curve per banding (32x4, 64x2, 128x1, 256x1, picked), over a histogram of real queries' top-50 neighbor Jaccards. Shows why 32x4 failed: its threshold (0.42) is far above where real neighbors are | M3 `plot`, data from M4 |
| F2 | `minhash_tune_heatmap.png` | Validation Recall@500, rows (x) by n_hashes (y), one panel per size, best max_candidates and p for each cell, value written in each cell | M3 `plot` |
| F3 | `minhash_max_candidates.png` | Recall@500 vs max_candidates (log x, "no cap" at the right) for the picked banding, one line per size, solid p = 1, dashed p = 2 | M3 `plot` |
| F4 | `minhash_jaccard_estimate.png` | Estimated vs exact Jaccard for 1,000 controlled-overlap pairs, with the ±3·sqrt(J(1−J)/n) band | M3 `plot` |
| F5 | `minhash_neighbor_recall.png` | LSH neighbor recall@N vs N, one line per size | M3 `plot`, data from M4 |
| F6 | `cost_vs_size.png` | 4 panels, log-log: fit time, query time per playlist, peak memory added, index size vs number of playlists. One line per method, error bars = min/max of 3 repeats | M6 |
| F7 | `recall_vs_size.png` | Recall@500 with 95% CI vs size, one line per method | M6 |
| F8 | `recall_vs_cost_1m.png` | At 1M: Recall@500 vs mean query time (log x), marker area = peak memory, each point labeled | M6 |
| F9 | `metrics_1m.png` | Grouped bars of the 4 metrics at 1M with CI, one bar per method | M6 |
| F10 | `recall_by_length.png`, `recall_by_popularity.png` | M8 failure analysis | M8 (CC); drawn by `notebooks/minhash_report_plots.py failure` |
| F11 | `minhash_scale.png` | Picked config on the test split vs size: recall with CI (filter vs no filter), fit time, query time, memory (RSS peak, index size, tracemalloc) | `notebooks/minhash_report_plots.py scale` |
| F12 | `minhash_tune_tradeoff.png` | Every validation tuning config, recall vs query time, rule's pick circled, final 1M pick starred | `notebooks/minhash_report_plots.py tradeoff` |

## 8. Prompts to give Copilot

Give Copilot one prompt at a time, then bring the result back to Claude Code for review
before the next one. Each prompt assumes Copilot can read the repo.

**M1 + M2:**

> Read plan.md, CLAUDE.md, and docs/minhash_plan.md. Implement tasks M1 and M2 from
> docs/minhash_plan.md section 5 exactly as written: the runner additions in
> src/run_experiment.py and the MinHash knobs in src/minhash_lsh.py. Do not change the hash
> family, tie-breaking, -1 padding, the split, or the metrics. Do not add dependencies; use
> only the standard library plus what is in requirements.txt. Keep run_once's output for
> existing flags the same. Add a unit test for every new function and flag in
> tests/test_run_experiment.py and tests/test_minhash_lsh.py, using the small fixture in
> tests/conftest.py, never the real data. Run `python -m pytest` and show me that every
> test passes. Add a row to docs/ai_log.md.

**M3:**

> Read docs/minhash_plan.md sections 3, 4, and 5 (M3) and notebooks/svd_experiments.py.
> Write notebooks/minhash_experiments.py with the subcommands tune, best, scale, ablation,
> and plot exactly as specified. Tuning uses data/processed/split_val.npz only; scale and
> ablation use data/processed/split.npz. Use prepare_run, score_recommendations, and
> set_banding from M1 and M2. tune must append each row as soon as it is done and skip
> configs already in the CSV. scale must run each repeat in a new process with
> subprocess. plot makes figures F1 to F5 from section 7 with matplotlib only, colors from
> notebooks/plot_style.py (create it with one fixed color per method). Seed 2026. Put the
> pure helpers (grid order, skip-done check, picking rule) in functions and unit test them
> in tests/test_minhash_experiments.py without the real data. Run pytest and show it
> passes. Add a row to docs/ai_log.md.

**M5 + M6:**

> Read docs/minhash_plan.md sections 4, 5 (M5, M6), and 7, and docs/svd_status.md on the
> lochlan/svd-draft branch. Write notebooks/final_benchmark.py (subcommands run and
> summary) and notebooks/final_plots.py (figures F6 to F9) exactly as specified. Each timed
> run is a fresh `python -m src.run_experiment` process with --measure-memory on
> data/processed/split.npz, 3 repeats, resumable. Put TODO comments in FINAL_CONFIGS where a
> teammate must confirm settings; do not guess Mueez's or Lochlan's final settings beyond
> what is in the repo. matplotlib only, colors from notebooks/plot_style.py. Unit test the
> summary and table code on a tiny made-up CSV. Run pytest and show it passes. Add a row to
> docs/ai_log.md.
