"""MinHash + LSH neighbor voting recommender (plan.md section 6A, task T6).

This is the reference implementation, written to be easy to read rather than fast.
T7 speeds up the signature and bucket steps and must give exactly the same output.

How it works:
1. MinHash: each playlist (a set of track indices) gets a signature of n_hashes
   numbers. Position i holds the smallest value of hash function h_i over the
   playlist's tracks. Two playlists agree at a position with probability equal to
   their Jaccard similarity, so the fraction of agreeing positions estimates it.
2. LSH: the signature is cut into `bands` bands of `rows` values each. Playlists
   whose values match on an entire band land in the same bucket for that band.
   Similar playlists share at least one bucket with high probability, so only
   bucket-mates need to be compared, not every playlist.
3. Recommend: neighbors are the query's bucket-mates (the best max_candidates by
   estimated Jaccard). Each track scores the sum of the estimated Jaccard of the
   neighbors that contain it. Query tracks are dropped and the top k returned.
"""

from collections import defaultdict

import numpy as np

from .metrics import PAD
from .split import SEED

# A Mersenne prime larger than any track index. Hash values are always below it.
PRIME = 2**31 - 1
# Signature value used for an empty playlist. It is never a real hash value.
EMPTY = PRIME


def make_hash_params(n_hashes=128, seed=SEED):
    """Draw the universal hash family h_i(x) = (a_i * x + b_i) mod PRIME.

    a_i is in [1, PRIME) and b_i in [0, PRIME). Because PRIME is prime and a_i is
    not 0, each h_i maps distinct track indices to distinct values.
    """
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=n_hashes, dtype=np.int64)
    b = rng.integers(0, PRIME, size=n_hashes, dtype=np.int64)
    return a, b


def set_signature(tracks, a, b):
    """MinHash signature of one set of track indices: shape (n_hashes,), uint32."""
    if len(tracks) == 0:
        return np.full(len(a), EMPTY, dtype=np.uint32)
    x = np.asarray(tracks, dtype=np.int64)
    # Row i holds h_i of every track. a and x are below 2**31, so a * x + b stays
    # below 2**63 and never overflows int64.
    hashes = (a[:, None] * x[None, :] + b[:, None]) % PRIME
    return hashes.min(axis=1).astype(np.uint32)


def minhash_signatures(X, a, b):
    """Signature of every row of a CSR matrix: shape (n_rows, n_hashes), uint32."""
    if X.shape[1] >= PRIME:
        raise ValueError("track indices must be smaller than PRIME")
    sigs = np.empty((X.shape[0], len(a)), dtype=np.uint32)
    for row in range(X.shape[0]):
        sigs[row] = set_signature(X.indices[X.indptr[row]:X.indptr[row + 1]], a, b)
    return sigs


def minhash_signatures_fast(X, a, b):
    """Vectorized MinHash signatures computed hash-by-hash over CSR storage."""
    if X.shape[1] >= PRIME:
        raise ValueError("track indices must be smaller than PRIME")
    n_rows = X.shape[0]
    n_hashes = len(a)
    sigs = np.full((n_rows, n_hashes), EMPTY, dtype=np.uint32)
    lengths = np.diff(X.indptr)
    nonempty = np.flatnonzero(lengths > 0)
    if nonempty.size == 0:
        return sigs
    starts = X.indptr[nonempty]
    cols = X.indices.astype(np.int64, copy=False)
    for i in range(n_hashes):
        vals = (a[i] * cols + b[i]) % PRIME
        mins = np.minimum.reduceat(vals, starts)
        sigs[nonempty, i] = mins.astype(np.uint32, copy=False)
    return sigs


def estimate_jaccard(sig_a, sig_b):
    """Fraction of signature positions where the two signatures agree.

    Also works with sig_a of shape (m, n_hashes) and sig_b of shape (n_hashes,),
    giving one estimate per row of sig_a.
    """
    return (sig_a == sig_b).mean(axis=-1)


def exact_jaccard(X, rows_a, rows_b):
    """True Jaccard |A and B| / |A or B| for each pair (rows_a[i], rows_b[i])."""
    A = X[rows_a]
    B = X[rows_b]
    inter = np.asarray(A.multiply(B).sum(axis=1)).ravel()
    union = np.diff(A.indptr) + np.diff(B.indptr) - inter
    return np.divide(inter, union, out=np.zeros(len(inter)), where=union > 0)


def lsh_threshold(bands, rows):
    """Approximate Jaccard at which a pair becomes likely to share a bucket.

    A pair with Jaccard J shares a given band with probability J**rows, so it
    shares at least one of the bands with probability 1 - (1 - J**rows)**bands.
    That S-shaped curve rises steeply near (1 / bands) ** (1 / rows).
    """
    return (1 / bands) ** (1 / rows)


def choose_bands(n_hashes, threshold):
    """Pick (bands, rows) with bands * rows <= n_hashes, threshold closest to target.

    For each rows value, use as many bands as fit, since more bands means more
    chances for a similar pair to collide.
    """
    best = None
    for rows in range(1, n_hashes + 1):
        bands = n_hashes // rows
        err = abs(lsh_threshold(bands, rows) - threshold)
        if best is None or err < best[0]:
            best = (err, bands, rows)
    return best[1], best[2]


def _band_key(sig, band, rows):
    """Bucket key for one band of a signature: the band's values as raw bytes."""
    return sig[band * rows:(band + 1) * rows].tobytes()


def build_buckets(sigs, bands, rows, indexed_rows):
    """One hash table per band, mapping a band key to the array of rows with it.

    Only indexed_rows go in the tables. Empty playlists are left out, since every
    empty playlist has the same signature and would match every other one.
    """
    tables = [defaultdict(list) for _ in range(bands)]
    for row in indexed_rows:
        for band in range(bands):
            tables[band][_band_key(sigs[row], band, rows)].append(row)
    return [{key: np.array(members, dtype=np.int64) for key, members in table.items()}
            for table in tables]


def build_bucket_tables_fast(sigs, bands, rows, indexed_rows):
    """Array-backed bucket tables for each band.

    Each band stores sorted unique keys plus a contiguous member array so lookups
    use binary search and slices instead of Python dicts of arrays.
    """
    tables = []
    keyed_dtype = np.dtype(f"V{4 * rows}")
    indexed_rows = np.asarray(indexed_rows, dtype=np.int64)

    for band in range(bands):
        band_slice = slice(band * rows, (band + 1) * rows)
        keys = np.ascontiguousarray(sigs[indexed_rows, band_slice]).view(keyed_dtype).ravel()
        order = np.argsort(keys, kind="mergesort")
        keys_sorted = keys[order]
        members_sorted = indexed_rows[order]
        unique_keys, starts = np.unique(keys_sorted, return_index=True)
        tables.append((unique_keys, starts, members_sorted))
    return tables


def find_candidates(query_sig, tables, rows):
    """Sorted unique rows that share at least one band bucket with the query."""
    hits = []
    for band, table in enumerate(tables):
        members = table.get(_band_key(query_sig, band, rows))
        if members is not None:
            hits.append(members)
    if not hits:
        return np.array([], dtype=np.int64)
    return np.unique(np.concatenate(hits))


def find_candidates_fast(query_sig, tables, rows):
    """Sorted unique candidate rows from the array-backed bucket tables."""
    hits = []
    keyed_dtype = np.dtype(f"V{4 * rows}")
    for band, (keys, starts, members) in enumerate(tables):
        band_slice = slice(band * rows, (band + 1) * rows)
        qkey = np.ascontiguousarray(query_sig[band_slice]).view(keyed_dtype).ravel()
        pos = np.searchsorted(keys, qkey)
        if pos.size == 0:
            continue
        pos = int(pos[0])
        if pos >= len(keys) or keys[pos] != qkey[0]:
            continue
        start = int(starts[pos])
        end = int(starts[pos + 1]) if pos + 1 < len(starts) else len(members)
        hits.append(members[start:end])
    if not hits:
        return np.array([], dtype=np.int64)
    return np.unique(np.concatenate(hits))


class MinHashLSHRecommender:
    """Recommend tracks by weighted votes from LSH neighbor playlists.

    Knobs (plan.md section 6A): n_hashes, bands, rows, max_candidates.
    """

    name = "minhash_lsh"

    def __init__(self, n_hashes=128, bands=32, rows=4, max_candidates=1000, seed=SEED):
        if bands * rows > n_hashes:
            raise ValueError("bands * rows must be at most n_hashes")
        self.n_hashes = n_hashes
        self.bands = bands
        self.rows = rows
        self.max_candidates = max_candidates
        self.seed = seed

    def fit(self, X_train):
        """Compute signatures for every training playlist and fill the band tables."""
        self.X_train = X_train
        self.a, self.b = make_hash_params(self.n_hashes, self.seed)
        self.signatures = minhash_signatures(X_train, self.a, self.b)
        nonempty = np.flatnonzero(np.diff(X_train.indptr) > 0)
        self.tables = build_buckets(self.signatures, self.bands, self.rows, nonempty)

    def neighbors(self, query_tracks):
        """Neighbor rows and their estimated Jaccard with the query.

        If there are more than max_candidates bucket-mates, keep the ones with the
        highest estimate (ties go to the lower row index).
        """
        query_sig = set_signature(query_tracks, self.a, self.b)
        cands = find_candidates(query_sig, self.tables, self.rows)
        est = estimate_jaccard(self.signatures[cands], query_sig)
        if len(cands) > self.max_candidates:
            keep = np.lexsort((cands, -est))[:self.max_candidates]
            cands, est = cands[keep], est[keep]
        return cands, est

    def recommend(self, query_rows, k=500):
        """Top k tracks per query row, best first, padded with -1 (plan.md section 4).

        Ties in score go to the lower track index. Scores are sums of multiples of
        1 / n_hashes, which floating point adds exactly, so the order is the same
        no matter what order the votes are added in.
        """
        n_queries = query_rows.shape[0]
        recs = np.full((n_queries, k), PAD, dtype=np.int64)
        for i in range(n_queries):
            query_tracks = query_rows.indices[query_rows.indptr[i]:query_rows.indptr[i + 1]]
            nbrs, weights = self.neighbors(query_tracks)
            if len(nbrs) == 0:
                continue
            # Every track in every neighbor gets that neighbor's weight as a vote.
            sub = self.X_train[nbrs]
            votes = np.repeat(weights, np.diff(sub.indptr))
            tracks, which = np.unique(sub.indices, return_inverse=True)
            scores = np.bincount(which, weights=votes)
            keep = ~np.isin(tracks, query_tracks) & (scores > 0)
            tracks, scores = tracks[keep], scores[keep]
            order = np.lexsort((tracks, -scores))[:k]
            recs[i, :len(order)] = tracks[order]
        return recs

    def index_size_mb(self):
        """Size of the signatures plus the bucket arrays, in MB (dict overhead not counted)."""
        n_bytes = self.signatures.nbytes
        n_bytes += sum(m.nbytes for table in self.tables for m in table.values())
        return n_bytes / 1e6


class MinHashLSHFastRecommender:
    """Faster MinHash+LSH with vectorized signatures and array-backed bucket tables."""

    name = "minhash_lsh_fast"

    def __init__(self, n_hashes=128, bands=32, rows=4, max_candidates=1000, seed=SEED):
        if bands * rows > n_hashes:
            raise ValueError("bands * rows must be at most n_hashes")
        self.n_hashes = n_hashes
        self.bands = bands
        self.rows = rows
        self.max_candidates = max_candidates
        self.seed = seed

    def fit(self, X_train):
        self.X_train = X_train
        self.a, self.b = make_hash_params(self.n_hashes, self.seed)
        self.signatures = minhash_signatures_fast(X_train, self.a, self.b)
        nonempty = np.flatnonzero(np.diff(X_train.indptr) > 0)
        self.tables = build_bucket_tables_fast(self.signatures, self.bands, self.rows, nonempty)

    def neighbors(self, query_tracks):
        query_sig = set_signature(query_tracks, self.a, self.b)
        cands = find_candidates_fast(query_sig, self.tables, self.rows)
        est = estimate_jaccard(self.signatures[cands], query_sig)
        if len(cands) > self.max_candidates:
            keep = np.lexsort((cands, -est))[: self.max_candidates]
            cands, est = cands[keep], est[keep]
        return cands, est

    def recommend(self, query_rows, k=500):
        recs = np.full((query_rows.shape[0], k), PAD, dtype=np.int64)
        for i in range(query_rows.shape[0]):
            query_tracks = query_rows.indices[query_rows.indptr[i] : query_rows.indptr[i + 1]]
            nbrs, weights = self.neighbors(query_tracks)
            if len(nbrs) == 0:
                continue
            sub = self.X_train[nbrs]
            votes = np.repeat(weights, np.diff(sub.indptr))
            tracks, which = np.unique(sub.indices, return_inverse=True)
            scores = np.bincount(which, weights=votes)
            keep = ~np.isin(tracks, query_tracks) & (scores > 0)
            tracks, scores = tracks[keep], scores[keep]
            order = np.lexsort((tracks, -scores))[:k]
            recs[i, : len(order)] = tracks[order]
        return recs

    def index_size_mb(self):
        n_bytes = self.signatures.nbytes
        n_bytes += sum(keys.nbytes + starts.nbytes + members.nbytes for keys, starts, members in self.tables)
        return n_bytes / 1e6
