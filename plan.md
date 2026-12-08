# Plan: Playlist Mining Comparison (CS 6/5140 / DS 4140 Final Project)

Team: James Kauffman, Lochlan Rockwood, Mueez Riaz
Data: Spotify Million Playlist Dataset (Kaggle mirror), 1,000,000 playlists, 2,262,292 unique tracks, 66,346,428 entries.

## 0. How to use this file

This file is the single source of truth for both AI tools.

* Claude Code owns the tasks marked [CC]: design, tricky algorithms, evaluation logic, debugging, and reviewing Copilot output.
* GitHub Copilot owns the tasks marked [GH]: routine implementation from the exact specs below.
* Every task has an interface and an acceptance check. A task is not done until its check passes.
* Course rule: AI use on the project must be understood by the person who submits it, and the final report must say what the AI suggested that we rejected. Keep the log in section 9 current. Each teammate must be able to explain every function they own.
* Autocomplete is always allowed. Chat or agent mode output goes in the AI log.

## 1. Research question

Given a playlist with some songs hidden, which method best recovers them: MinHash/LSH neighbor voting, frequent itemset rules, or truncated SVD? How do accuracy, runtime, and memory change as the data grows from 10k to 100k to 1M playlists? Do cheap set sketches keep up with linear algebra?

The project is a comparison of mining methods. A classifier is not the focus. The recovery task is only the evaluation metric.

## 2. Open decisions (settle with the full team before coding)

Settled by the full team in T1 on 2026-11-01. Change them only by agreement, and record any change here.

| Decision | Agreed | Why |
|---|---|---|
| Track or artist level | Track level | Matches the proposal, richer signal |
| Sets or multisets | Sets (dedupe repeated tracks) | Jaccard and itemsets assume sets |
| Track indexing across sizes | One global track index from the full 1M matrix. `playlists_10k.npz` and `playlists_100k.npz` are the first 10k and 100k rows of the full matrix, with the same columns | Hidden track indices and test rows mean the same thing at every size |
| Rare tracks | Drop tracks in fewer than 5 playlists for the main runs, keep full vocabulary for one ablation. `data_prep.py` keeps the full vocabulary; the filter is a separate step after the split. Counts come from the training matrix of the size being run (hidden tracks excluded). Filtered columns are zeroed, never renumbered. Hidden sets are not changed by the filter, so a filtered hidden track counts as a miss | Cuts noise and matrix width, must be reported. Counting on the full data would let hidden tracks decide the vocabulary, and dropping filtered tracks from H would make the task look easier than it is |
| Min playlist length for testing | 10 tracks | Need something to hide and something to query with |
| Hidden fraction | 20 percent of tracks, at least 1 (floor of 0.2 x length) | Standard recovery setup |
| Test playlists | 1,000, drawn once from eligible playlists in the first 10k rows, reused at every size | Same test set at 10k, 100k, 1M, so results are comparable |
| Validation playlists | 1,000, same pool and rules, disjoint from the test rows. Used for all tuning (T16) | Test set is never used to pick settings |
| Short recommendation lists | Pad with -1 up to K | Fixed (n_queries, K) shape; padding never counts as a hit |
| Cutoff K | 500 recommendations per playlist | Matches RecSys Challenge 2018 |
| Random seed | 2026 | Fixed everywhere |

## 3. Repo layout

```
Final Project/
  plan.md
  README.md
  requirements.txt
  src/
    data_prep.py        # JSON -> CSR, vocab, split
    split.py            # hold out logic
    metrics.py          # recall, R precision, NDCG, hit rate
    baselines.py        # popularity, random
    minhash_lsh.py      # method A
    itemsets.py         # method B
    svd_rec.py          # method C
    synthetic.py        # generators
    bench.py            # timing and memory harness
    run_experiment.py   # CLI driver
  tests/
  notebooks/            # plots only, no core logic
  results/              # csv outputs, one row per run
  figures/
  docs/
    ai_log.md
  data/                 # gitignored
    raw/  processed/
```

Add `data/` and `results/*.parquet` to `.gitignore`. Raw data never goes in git.

## 4. Data contracts (all tasks depend on these)

* `data/processed/playlists.npz`: scipy CSR, shape (n_playlists, n_tracks), dtype float32, values 0 or 1. Row i is playlist i, column j is track j. Column indices sorted within each row.
* `data/processed/tracks.parquet`: columns `track_idx`, `track_uri`, `track_name`, `artist_name`, `playlist_count`.
* `data/processed/split.npz`: `test_rows` (sorted int array), `hidden_indptr` and `hidden_indices` (hidden[i] = `hidden_indices[hidden_indptr[i]:hidden_indptr[i+1]]`, a sorted int array of hidden track indices for test_rows[i], stored CSR style so loading needs no pickle), `seed`. Always read and write it with `src.split.load_split` / `save_split`, which return `hidden` as a list of arrays. (Changed 2026-11-01 from an object array.)
* Training matrix = all rows except `test_rows`, plus each test row with its hidden tracks removed. The hidden tracks must never appear in any method's training data. Add a test that asserts this.
* Subsets for scaling: `playlists_10k.npz`, `playlists_100k.npz`, full. The subsets are the first 10k and 100k rows of the full matrix and keep its full column count. Test rows are drawn once from the first 10k rows and reused across sizes so results are comparable (section 2).

Every method exposes the same interface:

```python
class Recommender:
    name: str
    def fit(self, X_train: "csr_matrix") -> None: ...
    def recommend(self, query_rows: "csr_matrix", k: int = 500) -> "np.ndarray":
        """Return int array (n_queries, k) of track indices, best first.
        Must exclude tracks already in the query row."""
```

If a method has fewer than k candidates for a query, it pads the rest of the row with -1. Padding never counts as a hit. No track may appear twice in a row. `src.metrics.assert_valid_recommendations` checks all of this. (Added 2026-11-01.)

## 5. Metrics

Per test playlist, with H the hidden set and R the ranked list of K:

* Recall@K = |R and H| / |H|
* R precision = |top |H| of R and H| / |H|
* NDCG@K with binary gain
* Hit rate@K = 1 if any hidden track recovered

Report the mean with a bootstrap 95 percent confidence interval across test playlists. Log: fit time, mean query time, peak memory, index size in MB.

## 6. Methods

### A. MinHash + LSH (set sketch)
* Implement MinHash ourselves with numpy (universal hash family, `n_hashes` default 128). Optionally cross check against `datasketch` on a small sample.
* LSH with bands and rows chosen from the target Jaccard threshold. Sweep (b, r) pairs.
* Recommend: find candidate neighbor playlists via LSH on the query's signature, score each candidate track by the sum of estimated Jaccard of neighbors that contain it, drop query tracks, return top K. If fewer than K tracks score above 0, pad with -1; there is no popularity fallback, so the comparison measures the method alone.
* Sanity experiment: on a 10k subset, compare LSH neighbors to exact Jaccard neighbors (brute force) and report neighbor recall.
* Knobs to sweep: n_hashes, bands, rows, max candidates.

### B. Frequent itemsets (rules)
* Do not use a generic FP growth call on 1M playlists. It will not finish. Mine singletons and pairs with sparse co occurrence counts (`X.T @ X`, thresholded by min_support), then extend to triples only on the 10k and 100k subsets.
* Recommend: for each query track, look up rules a -> b with confidence and lift; aggregate scores per candidate track (sum or max, test both); drop query tracks; top K.
* Knobs: min_support, min_confidence, pairs only vs triples, aggregation rule.
* Memory is the main risk. Track the number of frequent pairs stored.

### C. Truncated SVD (low rank)
* `scipy.sparse.linalg.svds` or `sklearn.decomposition.TruncatedSVD` on the playlist by track matrix, rank k in {32, 64, 128, 256}.
* Recommend: project query q to latent space, reconstruct scores q V_k V_k^T, drop query tracks, top K.
* Try plain binary, and a TF-IDF style down weighting of popular tracks. Report both.

### Baselines
* Popularity: top K most frequent tracks not in the query.
* Random: uniform tracks. Floor for sanity.

## 7. Task list

### Phase 1: Foundation (Nov 1 to Nov 3)

| ID | Owner tool | Task | Acceptance check |
|---|---|---|---|
| T1 | [CC] | Confirm the open decisions in section 2 with the team and record them | Table updated and agreed by all three (done 2026-11-01) |
| T2 | [GH] | Repo skeleton, `requirements.txt`, `.gitignore`, `README.md` with setup steps | `pip install -r requirements.txt` works on a clean venv |
| T3 | [GH] | `data_prep.py`: stream the 1,000 JSON files once, map `track_uri` to int index, build CSR, write `tracks.parquet`. Stream one file at a time, do not load 5.4 GB at once | Row count 1,000,000, col count 2,262,292, nnz about 66.3M before dedupe, matches the dataset stats script |
| T4 | [CC] | `split.py` and `metrics.py`: seeded hold out, leakage test, metrics with bootstrap CI | Unit tests: perfect recommender gives recall 1.0, empty gives 0.0, hidden tracks absent from training |
| T4b | [CC] | `python -m src.split`: build the test and validation splits from the full matrix and write `split.npz` and `split_val.npz` (same format) | Rerunning gives identical files; validation rows disjoint from test rows; all rows in the first 10k |
| T4c | [CC] | Rare-track filter from section 2: `split.filter_rare_tracks`, applied in `run_experiment` after `build_train` (`--min-track-count`, default 5, 0 for the ablation) | Counts use training rows only; columns emptied, never renumbered; hidden sets unchanged (done 2026-11-01) |
| T5 | [GH] | `baselines.py` and `run_experiment.py` CLI that runs any Recommender and appends a row to `results/runs.csv` | `python -m src.run_experiment --method popularity --size 10k` writes one row |

### Phase 2: First working versions on 100k (Nov 4 to Nov 8)

| ID | Owner tool | Task | Acceptance check |
|---|---|---|---|
| T6 | [CC] | `minhash_lsh.py` core: signatures, banding, candidate lookup, scoring | On 1,000 pairs with true Jaccard spread over 0 to 0.9: mean absolute error at most 0.05, and at least 95 percent of pairs within 3·sqrt(J(1−J)/n_hashes) of exact. (Revised 2026-11-01: a 0.05 bound on every pair fails about 18 percent of pairs by chance at 128 hashes, and random real pairs have J near 0, which tests nothing) |
| T7 | [GH] | Vectorize `minhash_signatures` and replace the per-band dicts in `build_buckets` / `find_candidates` with sorted-array bucket tables (needed for memory at 1M). Keep the hash family, tie-breaking, and -1 padding from T6 | Identical signatures, candidate sets, and recommendations to the T6 reference on a 1k sample; bucket tables at least 5x smaller in real memory; signatures no slower than the reference. (Revised 2026-11-01: the original "5x faster fit" is not reachable in plain numpy, since the hash arithmetic dominates and the reference loop is already near the limit. Measured at 100k: fit 1.3x faster, bucket memory 1,151 MB to 80 MB. Done) |
| T8 | [CC] | `itemsets.py` pair mining via sparse co occurrence and rule scoring | Pair counts match a brute force count on a 1k sample |
| T9 | [GH] | `svd_rec.py` wrapper with the Recommender interface, rank sweep config | Runs for k=64 on 100k and beats random |
| T10 | [GH] | `bench.py`: wall time, peak RSS (psutil), index size, wrapped around fit and recommend | Reports plausible numbers on the popularity baseline |
| T11 | [CC] | First full comparison on 100k, all methods plus baselines. Review for leakage and bugs | Table of Recall@500 and NDCG for 5 methods in `results/` |

### Phase 3: Intermediate report (due Nov 3)

Due Nov 3 (corrected 2026-11-02; earlier drafts said Nov 11), at most 1 page per student, so 3 pages total.

| ID | Owner tool | Task |
|---|---|---|
| T12 | [CC] | Draft the report from `results/`: progress, what worked, what did not, ideas to improve, planned experiments |
| T13 | [GH] | Two or three quick plots (recall vs method, time vs method) saved to `figures/` |
| T14 | team | Each person writes their own page about their own method. Submit via Canvas before 10am |

Note: project.md mentions peer review in class on Nov 3 and the report due Nov 11. Check Canvas for the real peer review date and the 7 minute instructor meeting slot.

### Phase 4: Full experiments (Nov 12 to Nov 24)

| ID | Owner tool | Task | Acceptance check |
|---|---|---|---|
| T15 | [GH] | Parameter sweeps via config files for each method | Each sweep writes rows to `results/sweeps.csv` |
| T16 | [CC] | Tune LSH (b, r), itemset thresholds, SVD rank using a validation split, not the test set | Chosen settings justified in a short note |
| T17 | [GH] | Scaling runs at 10k, 100k, 1M for the best config of each method | Rows for 3 sizes x 3 methods with time and memory |
| T18 | [CC] | `synthetic.py`: four generators from our data collection notes (independent popularity, degree preserving shuffle, LDA style topics, cluster plus noise, plus preferential attachment) | Independent popularity data gives near random recall for all methods; cluster plus noise data favors itemsets and MinHash |
| T19 | [GH] | Run all methods on synthetic data, including sizes above 1M if memory allows | Results saved with generator name and parameters |
| T20 | [CC] | Failure analysis: why did the winner win, where does each method break (short playlists, rare tracks, niche genres) | 1 page of findings backed by figures |

### Phase 4b: Finish MinHash/LSH and the shared timing run (Dec 7 to Dec 8)

Full specs, tuning grid, figure list, and Copilot prompts are in `docs/minhash_plan.md`.
These carry out T16 and T17 for MinHash and the cross-method timing for all methods.

| ID | Owner tool | Task | Acceptance check |
|---|---|---|---|
| M0 | team | Merge `lochlan/svd-draft` runner changes (`--measure-memory`) into main | M1 builds on main with no conflict (done 2026-12-07, merged locally) |
| M1 | [GH] | Runner: `prepare_run`, `score_recommendations`, `index_size_mb`/`machine`/`extra` columns, `--save-recs`, `--trace-malloc`, `--weight-power` | Old flags give the same metrics; tests pass |
| M2 | [GH] | MinHash: `weight_power`, uncapped `max_candidates`, `set_banding`, `extra_stats` | p = 1 and `set_banding` give identical recs to a fresh fit; T7 equality test passes |
| M3 | [GH] | `notebooks/minhash_experiments.py`: tune (validation, 10k/100k/1M), best, scale (test, 3 repeats, own process), ablation, plot F1 to F5 | Resumable; rows in `results/minhash_tune.csv` and `minhash_scale.csv` |
| M4 | [CC] | Exact-Jaccard kNN recommender and LSH neighbor recall vs exact neighbors (plan 6A sanity check) | Neighbor recall table at 3 sizes; exact Jaccard matches brute force (done 2026-12-07: `src/exact_knn.py`, `notebooks/minhash_sanity.py`) |
| M5 | [GH] | `notebooks/final_benchmark.py`: final config of every method, 3 sizes, 3 repeats, one machine | `results/final_table.md` with median time, memory, metrics + CI |
| M6 | [GH] | `notebooks/final_plots.py`: figures F6 to F9 | PNGs in `figures/` |
| M7 | [CC] | Review [GH] output, pick the MinHash config by the rule fixed in advance, write `docs/minhash_tuning_note.md` | Choice comes from validation only |
| M8 | [CC] | MinHash failure analysis (by query length and hidden-track popularity) | Figure F10 and a short write-up |

### Phase 5: Writing and poster (Nov 25 to Dec 18)

| ID | Owner tool | Task | Due |
|---|---|---|---|
| T21 | [GH] | Final figures, clean notebooks, reproducible `make all` or `run_all.sh` | Nov 30 |
| T22 | [CC] | Ethics section draft (0.5 to 2 pages): privacy of user created playlists, popularity bias and fairness to small artists, filter bubbles, de anonymization risk | Dec 1 |
| T23 | team | Final report, at most 4 pages per student, with a clear role table in the appendix, ethics section clearly labeled, AI use and rejected suggestions included | Dec 8, 11:59pm |
| T24 | team | Poster outline, 3x2 feet PDF, same title as report. Built around figures, not text | Dec 10, 11:59pm |
| T25 | team | Poster final version, approved by instructor or TA, then marked FINAL in Canvas | about noon Dec 9 (confirm) |
| T26 | team | Poster session, practice the 3 to 5 minute pitch | Dec 18, 10:30am to 12:30pm |

## 8. Proposed roles (confirm in T1)

* Person 1: MinHash/LSH (T6, T7), plus data prep
* Person 2: Frequent itemsets (T8), plus metrics and benchmarking
* Person 3: Truncated SVD (T9), plus synthetic data and scaling

Each person is the author of record for their method and must be able to explain it at the poster, since the instructor can question any partner on the whole project.

## 9. AI log (keep in `docs/ai_log.md`)

One row per meaningful AI interaction:

| Date | Person | Tool (Claude Code or Copilot) | What I asked | What it suggested | Kept, changed, or rejected, and why |
|---|---|---|---|---|---|

The final report needs a short paragraph on what the AI suggested that we rejected, so write rejections down when they happen.

## 10. Copilot context file

Create `.github/copilot-instructions.md` with this content:

```
This repo is a data mining course project comparing MinHash/LSH, frequent itemsets,
and truncated SVD on the Spotify Million Playlist Dataset. Read plan.md first.
Rules: follow the Recommender interface in plan.md section 4. Use scipy CSR matrices,
never dense arrays of playlists by tracks. Fixed seed 2026. Hidden tracks must never
reach training data. Write a unit test for every new function. Do not add dependencies
without asking. Keep functions small and documented. When a task in plan.md says
[CC], do not implement it; ask the user to run it in Claude Code.
```

Add a matching `CLAUDE.md` for Claude Code that says: read plan.md, own [CC] tasks, review [GH] output for leakage and correctness before accepting.

## 11. Risks and mitigations

* Memory at 1M playlists: always use sparse CSR, int32 indices, process in batches of queries, report peak memory.
* Frequent pairs explode: raise min_support, cap stored pairs, report how many were kept.
* Evaluation leakage: the leakage test in T4 must run in CI before any result is trusted.
* Mirror goes down: fallback is the Playlist2vec dataset on Zenodo. Verify md5sums once the download completes.
* Compute limits on laptops: develop on 10k and 100k, run 1M only after code is stable. Ask about CHPC or other shared compute early.
* Scope creep: three methods, one task, one scaling study. Extras only after T17 is finished.
