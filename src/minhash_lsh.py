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


def minhash_signatures_fast(X, a, b, block=256):
    """Same output as minhash_signatures, computed `block` rows at a time.

    For each block, hash all of its tracks with every hash function at once, then
    np.minimum.reduceat takes the minimum over each row's slice of tracks.

    Measured 2026-11-01 at 100k rows: about 1.3x faster than the row loop. The hash
    arithmetic itself dominates, so plain numpy cannot do much better. Hashing the
    whole matrix in one pass was slower, because the arrays no longer fit in cache.
    """
    if X.shape[1] >= PRIME:
        raise ValueError("track indices must be smaller than PRIME")
    sigs = np.full((X.shape[0], len(a)), EMPTY, dtype=np.uint32)
    for lo in range(0, X.shape[0], block):
        hi = min(lo + block, X.shape[0])
        rows = np.arange(lo, hi)
        nonempty = rows[np.diff(X.indptr[lo:hi + 1]) > 0]
        if nonempty.size == 0:
            continue
        start = X.indptr[nonempty[0]]
        x = X.indices[start:X.indptr[hi]].astype(np.int64)
        hashes = (a[:, None] * x[None, :] + b[:, None]) % PRIME
        # Offsets of each nonempty row's first track inside this block's slice.
        sigs[nonempty] = np.minimum.reduceat(hashes, X.indptr[nonempty] - start, axis=1).T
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


def _band_keys(sigs, band, rows):
    """Each row's band values viewed as one opaque key (the same bytes as _band_key)."""
    band_values = np.ascontiguousarray(sigs[..., band * rows:(band + 1) * rows])
    return band_values.view(np.dtype(f"V{4 * rows}"))[..., 0]


def build_bucket_tables_fast(sigs, bands, rows, indexed_rows):
    """Same buckets as build_buckets, stored as sorted arrays instead of dicts.

    For each band: sort the indexed rows by their key so rows with equal keys sit
    next to each other. Store each distinct key once (keys), the sorted rows
    (members), and bounds, where bucket j is members[bounds[j]:bounds[j + 1]].
    A lookup is a binary search in keys. Rows are stored as int32 to save memory.
    """
    indexed_rows = np.asarray(indexed_rows, dtype=np.int32)
    indexed_sigs = sigs[indexed_rows]  # one copy, reused by every band
    tables = []
    for band in range(bands):
        keys = _band_keys(indexed_sigs, band, rows)
        order = np.argsort(keys, kind="stable")  # stable keeps rows ascending per bucket
        unique_keys, starts = np.unique(keys[order], return_index=True)
        bounds = np.append(starts, len(order)).astype(np.int32)
        tables.append((unique_keys, bounds, indexed_rows[order]))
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
    """Same result as find_candidates, using the sorted-array tables."""
    hits = []
    for band, (keys, bounds, members) in enumerate(tables):
        query_key = _band_keys(query_sig, band, rows)
        pos = np.searchsorted(keys, query_key)
        if pos < len(keys) and keys[pos] == query_key:
            hits.append(members[bounds[pos]:bounds[pos + 1]])
    if not hits:
        return np.array([], dtype=np.int64)
    return np.unique(np.concatenate(hits)).astype(np.int64)


class MinHashLSHRecommender:
    """Recommend tracks by weighted votes from LSH neighbor playlists.

    Knobs (plan.md section 6A): n_hashes, bands, rows, max_candidates, weight_power.
    """

    name = "minhash_lsh"

    def __init__(self, n_hashes=128, bands=32, rows=4, max_candidates=1000, seed=SEED,
                 weight_power=1.0):
        if bands * rows > n_hashes:
            raise ValueError("bands * rows must be at most n_hashes")
        self.n_hashes = n_hashes
        self.bands = bands
        self.rows = rows
        self.max_candidates = max_candidates
        self.seed = seed
        self.weight_power = weight_power

    def fit(self, X_train):
        """Compute signatures for every training playlist and fill the band tables."""
        self.X_train = X_train
        self.a, self.b = make_hash_params(self.n_hashes, self.seed)
        self.signatures = self._signatures(X_train)
        nonempty = np.flatnonzero(np.diff(X_train.indptr) > 0)
        self.indexed_rows = nonempty
        self.tables = self._build_tables(nonempty)

    # The next three methods are the only steps MinHashLSHFastRecommender replaces.
    def _signatures(self, X):
        return minhash_signatures(X, self.a, self.b)

    def _build_tables(self, indexed_rows):
        return build_buckets(self.signatures, self.bands, self.rows, indexed_rows)

    def _find_candidates(self, query_sig):
        return find_candidates(query_sig, self.tables, self.rows)

    def neighbors(self, query_tracks):
        """Neighbor rows and their estimated Jaccard with the query.

        If max_candidates is a positive int and there are more bucket-mates than it,
        keep the ones with the highest estimate (ties go to the lower row index).
        max_candidates=None or 0 keeps every bucket-mate.
        """
        query_sig = set_signature(query_tracks, self.a, self.b)
        cands = self._find_candidates(query_sig)
        est = estimate_jaccard(self.signatures[cands], query_sig)
        # Store raw count before capping so recommend() can include it in extra_stats.
        self._raw_candidate_count = len(cands)
        if self.max_candidates and len(cands) > self.max_candidates:
            keep = np.lexsort((cands, -est))[:self.max_candidates]
            cands, est = cands[keep], est[keep]
        return cands, est

    def recommend(self, query_rows, k=500):
        """Top k tracks per query row, best first, padded with -1 (plan.md section 4).

        Ties in score go to the lower track index. With weight_power 1 (or 2), scores
        are sums of multiples of 1 / n_hashes (or 1 / n_hashes**2), which floating
        point adds exactly when n_hashes is a power of two, so the order does not
        depend on the order the votes are added in. A fractional weight_power loses
        that guarantee, but the order is still deterministic run to run.

        After returning, self.extra_stats holds mean_candidates, median_candidates
        (pre-cap bucket-mate count), and frac_no_candidates across all queries.
        """
        n_queries = query_rows.shape[0]
        recs = np.full((n_queries, k), PAD, dtype=np.int64)
        raw_counts = np.empty(n_queries, dtype=np.int64)
        for i in range(n_queries):
            query_tracks = query_rows.indices[query_rows.indptr[i]:query_rows.indptr[i + 1]]
            nbrs, weights = self.neighbors(query_tracks)
            raw_counts[i] = self._raw_candidate_count
            if len(nbrs) == 0:
                continue
            # Every track in every neighbor gets that neighbor's weight as a vote.
            sub = self.X_train[nbrs]
            votes = np.repeat(weights ** self.weight_power, np.diff(sub.indptr))
            tracks, which = np.unique(sub.indices, return_inverse=True)
            scores = np.bincount(which, weights=votes)
            keep = ~np.isin(tracks, query_tracks) & (scores > 0)
            tracks, scores = tracks[keep], scores[keep]
            order = np.lexsort((tracks, -scores))[:k]
            recs[i, :len(order)] = tracks[order]
        self.extra_stats = {
            "frac_no_candidates": float((raw_counts == 0).mean()),
            "mean_candidates": float(raw_counts.mean()),
            "median_candidates": float(np.median(raw_counts)),
        }
        return recs

    def index_size_mb(self):
        """Size of the signatures plus the bucket arrays, in MB (dict overhead not counted)."""
        n_bytes = self.signatures.nbytes
        n_bytes += sum(m.nbytes for table in self.tables for m in table.values())
        return n_bytes / 1e6


class MinHashLSHFastRecommender(MinHashLSHRecommender):
    """Same recommendations as MinHashLSHRecommender (task T7), built faster.

    Only the signature and bucket steps change; neighbor selection and scoring are
    inherited, so the two classes cannot drift apart. Use this one for experiments.
    """

    name = "minhash_lsh_fast"

    def _signatures(self, X):
        return minhash_signatures_fast(X, self.a, self.b)

    def _build_tables(self, indexed_rows):
        return build_bucket_tables_fast(self.signatures, self.bands, self.rows, indexed_rows)

    def _find_candidates(self, query_sig):
        return find_candidates_fast(query_sig, self.tables, self.rows)

    def set_banding(self, bands, rows):
        """Rebuild only the bucket tables for a new (bands, rows) without re-signing.

        Requires fit() to have been called first. Raises if bands * rows > n_hashes.
        """
        if bands * rows > self.n_hashes:
            raise ValueError("bands * rows must be at most n_hashes")
        self.bands = bands
        self.rows = rows
        self.tables = self._build_tables(self.indexed_rows)

    def index_size_mb(self):
        """Size of the signatures plus all bucket arrays, in MB."""
        n_bytes = self.signatures.nbytes
        n_bytes += sum(k.nbytes + b.nbytes + m.nbytes for k, b, m in self.tables)
        return n_bytes / 1e6
