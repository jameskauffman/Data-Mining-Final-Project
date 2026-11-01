# Data Mining Final Project

This project compares MinHash/LSH, frequent itemsets, and truncated SVD on the Spotify Million Playlist Dataset.

## Local setup

Use the project virtual environment with Python 3.12 (do not use the system `python`, which is 3.6 32-bit):

```powershell
cd "C:\Users\jamwa\Coding Projects\Data Mining\Final Project\Data-Mining-Final-Project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows Command Prompt, use:

```cmd
cd /d "C:\Users\jamwa\Coding Projects\Data Mining\Final Project\Data-Mining-Final-Project"
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Verify the environment

```powershell
python --version
python -m pytest
```

The project expects the raw MPD mirror in `archive (4)/data/mpd.slice.*.json` and keeps `data/` and `results/*.parquet` ignored by git. See `plan.md` for the full research plan and data contracts.
