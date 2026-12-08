# Data Mining Final Project

This project compares MinHash/LSH, frequent itemsets, and truncated SVD on the Spotify Million Playlist Dataset. Read `plan.md` first: it has the research question, the agreed settings (section 2), the data contracts (section 4), and who owns each task.

## 1. Set up Python

You need **Python 3.12** (3.11 or newer works; the pinned numpy and pandas versions do not install on older Pythons). Run these from the repo folder.

Windows (PowerShell). `py -3.12` picks the right Python even if plain `python` is an older one:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check it worked (after activating the venv, `python` means the venv's Python):

```bash
python --version
python -m pytest
```

All tests should pass. They use small fake data, so they run without the real dataset.

## 2. Get the data

The raw data (about 5.4 GB, 1,000 files named `mpd.slice.<start>-<end>.json`) is not in git. Download the Spotify Million Playlist Dataset from Kaggle and unzip it so the slice files sit in `archive (4)/data/` inside the repo. That folder, `data/`, and `results/*.parquet` are gitignored, so nothing large gets committed. If you put the files somewhere else, pass `--raw-dir <folder>` in the next step.

## 3. Run the pipeline

```bash
python -m src.data_prep                                   # JSON -> data/processed/ (about 3 min, about 4 GB RAM)
python -m src.split                                       # test and validation splits
python -m src.run_experiment --method popularity --size 10k
```

`run_experiment` appends one row to `results/runs.csv`. Methods: `popularity`, `random`, `minhash_lsh`, `frequent_itemsets`, `svd`, `svd_knn`. Sizes: `10k`, `100k`, `full`. Useful options:

* `--split-path data/processed/split_val.npz` while tuning. Never tune on the test split.
* `--min-track-count 0` for the full-vocabulary ablation (the default 5 drops rare tracks, plan.md section 2).
* `--bands`, `--rows`, `--n-hashes`, `--max-candidates` for MinHash/LSH.
* `--rank`, `--svd-method power|scipy`, `--svd-weighting none|idf`, `--svd-rescale`, `--svd-dtype float32`, `--svd-ncv` for SVD. `--method svd_knn --svd-neighbors 200` is the kNN-in-SVD-space variant. `python -m notebooks.svd_experiments --help` runs every SVD experiment; results and configs are in `docs/svd_results.md`.
* `--measure-memory` adds a `peak_mem_mb` column (memory added during fit + recommend). Write those runs to their own CSV.

## AI use

Log every meaningful AI interaction in `docs/ai_log.md`, including suggestions you rejected and why. The final report needs this.
