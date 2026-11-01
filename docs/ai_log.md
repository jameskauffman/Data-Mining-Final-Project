# AI log

One row per meaningful AI interaction (plan.md section 9). Write rejections down when
they happen; the final report needs a paragraph on what the AI suggested that we rejected.

| Date | Person | Tool (Claude Code or Copilot) | What I asked | What it suggested | Kept, changed, or rejected, and why |
|---|---|---|---|---|---|
| 2026-11-01 | James Kauffman | Claude Code | Set up CLAUDE.md, `.github/copilot-instructions.md`, this log, and `.gitignore` (adding `archive (4)/`); then implement T4 (`src/split.py`, `src/metrics.py`, tests) | Created the context files and gitignore. Proposed a T4 design and flagged gaps in plan.md: no padding rule for short lists, object array in `split.npz` needs pickle, test-row reuse across sizes needs prefix subsets and a shared vocabulary, `playlist_count` includes hidden tracks, no test-set size or validation split, raw data is in `archive (4)/` not `data/raw`, default `python` is 3.6 32-bit. Then wrote `src/split.py`, `src/metrics.py`, 26 tests | Kept the design. Changed the plan.md contract: `split.npz` stores hidden sets as flat CSR-style arrays instead of an object array, and short recommendation lists are padded with -1. Chose a Python 3.12 venv plus pytest over stdlib unittest. Vocabulary and subset question left for the team (T1/T3) |
