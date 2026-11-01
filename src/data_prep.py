"""Build the playlist matrix and track table from MPD slice JSON files (plan.md T3).

The pipeline streams one JSON file at a time, keeps playlists in pid order, maps
track_uri to one global track index in first-seen order, and writes:

* playlists.npz
* playlists_10k.npz
* playlists_100k.npz
* tracks.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _slice_start(path: Path) -> int:
    """Return the numeric lower bound from a file name like mpd.slice.1000-1999.json."""
    name = path.name
    parts = name.split(".")
    if len(parts) < 3:
        raise ValueError(f"unexpected slice file name: {name}")
    range_part = parts[2]
    return int(range_part.split("-")[0])


def iter_mpd_slice_paths(raw_dir: Path):
    """Yield MPD slice paths ordered by their numeric range start."""
    files = sorted(raw_dir.glob("mpd.slice.*.json"), key=_slice_start)
    for path in files:
        yield path


def iter_playlist_rows(slice_paths):
    """Yield (pid, unique_track_uris, unique_track_names, unique_artist_names)."""
    for path in slice_paths:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        playlists = sorted(payload["playlists"], key=lambda p: p["pid"])
        for playlist in playlists:
            seen = set()
            uris = []
            names = []
            artists = []
            for track in playlist["tracks"]:
                uri = track["track_uri"]
                if uri in seen:
                    continue
                seen.add(uri)
                uris.append(uri)
                names.append(track["track_name"])
                artists.append(track["artist_name"])
            yield int(playlist["pid"]), uris, names, artists


def build_playlist_matrix_and_tracks(slice_paths):
    """Build the binary CSR matrix and tracks dataframe from slice paths."""
    track_to_idx = {}
    track_uris = []
    track_names = []
    artist_names = []
    playlist_counts = []

    indptr = [0]
    indices = []
    next_expected_row = 0

    for pid, uris, names, artists in iter_playlist_rows(slice_paths):
        if pid < next_expected_row:
            raise ValueError("playlists must be processed in strictly increasing pid order")
        while next_expected_row < pid:
            indptr.append(len(indices))
            next_expected_row += 1

        row_indices = []
        for uri, track_name, artist_name in zip(uris, names, artists):
            idx = track_to_idx.get(uri)
            if idx is None:
                idx = len(track_uris)
                track_to_idx[uri] = idx
                track_uris.append(uri)
                track_names.append(track_name)
                artist_names.append(artist_name)
                playlist_counts.append(0)
            row_indices.append(idx)

        if row_indices:
            row_indices = np.sort(np.asarray(row_indices, dtype=np.int32))
            indices.extend(row_indices.tolist())
            for track_idx in row_indices:
                playlist_counts[int(track_idx)] += 1

        indptr.append(len(indices))
        next_expected_row = pid + 1

    n_playlists = len(indptr) - 1
    n_tracks = len(track_uris)
    data = np.ones(len(indices), dtype=np.float32)
    X = sp.csr_matrix(
        (
            data,
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int32),
        ),
        shape=(n_playlists, n_tracks),
        dtype=np.float32,
    )
    X.sort_indices()

    tracks = pd.DataFrame(
        {
            "track_idx": np.arange(n_tracks, dtype=np.int32),
            "track_uri": track_uris,
            "track_name": track_names,
            "artist_name": artist_names,
            "playlist_count": np.asarray(playlist_counts, dtype=np.int32),
        }
    )
    return X, tracks


def write_outputs(X, tracks, out_dir: Path):
    """Write matrix/table outputs plus the 10k and 100k prefix subsets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out_dir / "playlists.npz", X)
    tracks.to_parquet(out_dir / "tracks.parquet", index=False)

    n_rows = X.shape[0]
    sp.save_npz(out_dir / "playlists_10k.npz", X[: min(10_000, n_rows), :])
    sp.save_npz(out_dir / "playlists_100k.npz", X[: min(100_000, n_rows), :])


def main(argv=None):
    """CLI entry point for plan.md task T3."""
    parser = argparse.ArgumentParser(description="Build playlist matrix and track table.")
    parser.add_argument("--raw-dir", default="archive (4)/data")
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args(argv)

    raw_dir = Path(args.raw_dir)
    slice_paths = list(iter_mpd_slice_paths(raw_dir))
    if not slice_paths:
        raise ValueError(f"no MPD slice files found in {raw_dir}")

    X, tracks = build_playlist_matrix_and_tracks(slice_paths)
    write_outputs(X, tracks, Path(args.out_dir))
    print(
        f"wrote matrix {X.shape} with nnz={X.nnz} and "
        f"{tracks.shape[0]} tracks to {args.out_dir}"
    )


if __name__ == "__main__":
    main()
