import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.data_prep import (
    build_playlist_matrix_and_tracks,
    iter_mpd_slice_paths,
    iter_playlist_rows,
    main,
    write_outputs,
)


def _write_slice(path: Path, playlists):
    path.write_text(json.dumps({"playlists": playlists}), encoding="utf-8")


def _row_tracks(X, row):
    return X.indices[X.indptr[row] : X.indptr[row + 1]]


def test_iter_mpd_slice_paths_uses_numeric_order(tmp_path):
    _write_slice(tmp_path / "mpd.slice.1000-1999.json", [])
    _write_slice(tmp_path / "mpd.slice.0-999.json", [])
    _write_slice(tmp_path / "mpd.slice.2000-2999.json", [])

    paths = list(iter_mpd_slice_paths(tmp_path))
    assert [p.name for p in paths] == [
        "mpd.slice.0-999.json",
        "mpd.slice.1000-1999.json",
        "mpd.slice.2000-2999.json",
    ]


def test_iter_playlist_rows_sorts_pids_and_dedupes_within_playlist(tmp_path):
    path = tmp_path / "mpd.slice.0-999.json"
    _write_slice(
        path,
        [
            {
                "pid": 2,
                "tracks": [
                    {"track_uri": "spotify:track:a", "track_name": "A", "artist_name": "AA"},
                    {"track_uri": "spotify:track:a", "track_name": "A", "artist_name": "AA"},
                    {"track_uri": "spotify:track:b", "track_name": "B", "artist_name": "BB"},
                ],
            },
            {
                "pid": 1,
                "tracks": [
                    {"track_uri": "spotify:track:c", "track_name": "C", "artist_name": "CC"},
                ],
            },
        ],
    )

    rows = list(iter_playlist_rows([path]))
    assert [pid for pid, _, _, _ in rows] == [1, 2]
    assert rows[1][1] == ["spotify:track:a", "spotify:track:b"]


def test_build_playlist_matrix_and_tracks_contract(tmp_path):
    first = tmp_path / "mpd.slice.0-999.json"
    second = tmp_path / "mpd.slice.1000-1999.json"
    _write_slice(
        first,
        [
            {
                "pid": 0,
                "tracks": [
                    {"track_uri": "spotify:track:x", "track_name": "X", "artist_name": "AX"},
                    {"track_uri": "spotify:track:y", "track_name": "Y", "artist_name": "AY"},
                    {"track_uri": "spotify:track:x", "track_name": "X", "artist_name": "AX"},
                ],
            }
        ],
    )
    _write_slice(
        second,
        [
            {
                "pid": 1,
                "tracks": [
                    {"track_uri": "spotify:track:y", "track_name": "Y", "artist_name": "AY"},
                    {"track_uri": "spotify:track:z", "track_name": "Z", "artist_name": "AZ"},
                ],
            }
        ],
    )

    X, tracks = build_playlist_matrix_and_tracks([first, second])

    assert X.shape == (2, 3)
    assert X.dtype == np.float32
    assert X.indices.dtype == np.int32
    assert X.has_canonical_format
    assert _row_tracks(X, 0).tolist() == [0, 1]
    assert _row_tracks(X, 1).tolist() == [1, 2]

    assert tracks["track_uri"].tolist() == [
        "spotify:track:x",
        "spotify:track:y",
        "spotify:track:z",
    ]
    assert tracks["track_idx"].tolist() == [0, 1, 2]
    assert tracks["playlist_count"].tolist() == [1, 2, 1]


def test_write_outputs_saves_full_and_prefix_matrices(tmp_path):
    X = sp.csr_matrix(
        np.array(
            [
                [1, 0, 1],
                [0, 1, 0],
                [1, 1, 0],
            ],
            dtype=np.float32,
        )
    )
    tracks = pd.DataFrame(
        {
            "track_idx": [0, 1, 2],
            "track_uri": ["a", "b", "c"],
            "track_name": ["A", "B", "C"],
            "artist_name": ["AA", "BB", "CC"],
            "playlist_count": [2, 2, 1],
        }
    )
    out_dir = tmp_path / "processed"
    write_outputs(X, tracks, out_dir)

    X_full = sp.load_npz(out_dir / "playlists.npz")
    X_10k = sp.load_npz(out_dir / "playlists_10k.npz")
    X_100k = sp.load_npz(out_dir / "playlists_100k.npz")
    tracks_loaded = pd.read_parquet(out_dir / "tracks.parquet")

    assert X_full.shape == (3, 3)
    assert X_10k.shape == (3, 3)
    assert X_100k.shape == (3, 3)
    assert tracks_loaded["track_uri"].tolist() == ["a", "b", "c"]


def test_main_end_to_end_on_tiny_fake_json(tmp_path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    raw_dir.mkdir()

    _write_slice(
        raw_dir / "mpd.slice.0-999.json",
        [
            {
                "pid": 0,
                "tracks": [
                    {"track_uri": "spotify:track:a", "track_name": "A", "artist_name": "AA"},
                    {"track_uri": "spotify:track:b", "track_name": "B", "artist_name": "BB"},
                ],
            },
            {
                "pid": 1,
                "tracks": [
                    {"track_uri": "spotify:track:b", "track_name": "B", "artist_name": "BB"},
                ],
            },
        ],
    )

    main(["--raw-dir", str(raw_dir), "--out-dir", str(out_dir)])
    X = sp.load_npz(out_dir / "playlists.npz")
    assert X.shape == (2, 2)
    assert _row_tracks(X, 0).tolist() == [0, 1]
    assert _row_tracks(X, 1).tolist() == [1]
