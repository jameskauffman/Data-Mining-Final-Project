This repo is a data mining course project comparing MinHash/LSH, frequent itemsets,
and truncated SVD on the Spotify Million Playlist Dataset. Read plan.md first.
Rules: follow the Recommender interface in plan.md section 4. Use scipy CSR matrices,
never dense arrays of playlists by tracks. Fixed seed 2026. Hidden tracks must never
reach training data. Write a unit test for every new function. Do not add dependencies
without asking. Keep functions small and documented. When a task in plan.md says
[CC], do not implement it; ask the user to run it in Claude Code.
