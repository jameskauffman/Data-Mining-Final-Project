# CLAUDE.md

Instructions for Claude Code sessions in this repo.

## Start here

1. Read `plan.md` in full before doing anything. It is the single source of truth for
   the research question, data contracts (section 4), metrics (section 5), and task
   ownership (section 7).
2. Check `docs/ai_log.md` to see what earlier sessions did.

## Ownership

* Claude Code owns the tasks marked **[CC]** in `plan.md`.
* GitHub Copilot owns the tasks marked **[GH]**. Do not implement those. If a [GH]
  task blocks a [CC] task, say so and ask the user how to proceed.
* Before any Copilot output is accepted, review it for hidden-track leakage and for
  correctness (see the checklist below), and report what you found.

## Review checklist for Copilot ([GH]) output

Leakage:
* Hidden tracks (from `split.npz`) never appear in any matrix passed to `fit`.
  Run `assert_no_leakage` from `src/split.py` on the training matrix.
* Popularity counts, IDF weights, vocab filters, and similar statistics are computed
  from `X_train`, not from `tracks.parquet` `playlist_count` or the full matrix, since
  those include the hidden tracks.
* Tuning uses a validation split, never the test rows (plan.md T16).
* `recommend` excludes tracks already in the query row and returns no duplicates.

Correctness:
* Follows the `Recommender` interface in plan.md section 4 exactly.
* Uses scipy CSR, never dense playlist x track arrays. Indices are int32 where possible.
* Uses seed 2026 for anything random.
* Has a unit test for every new function, and the tests actually pass.
* No new dependencies were added without the user agreeing.

## Working rules

* Explain design choices in plain language. Every teammate must be able to explain
  every function they own to the instructor.
* Do not add dependencies without asking.
* Raw data lives in `archive (4)/` and is gitignored. Never modify or commit it.
  `data/` (raw and processed) is also gitignored.
* Add a row to `docs/ai_log.md` for each meaningful session, including any suggestion
  that was rejected and why. The final report needs this.
