"""One fixed color, label, and marker per method so every figure matches.

Colors are the Okabe-Ito colorblind-safe palette.
"""

METHOD_COLORS = {
    "random": "#999999",
    "popularity": "#E69F00",
    "minhash_lsh": "#0072B2",
    "exact_knn": "#56B4E9",
    "frequent_itemsets": "#009E73",
    "svd": "#D55E00",
    "svd_knn": "#CC79A7",
}

METHOD_LABELS = {
    "random": "Random",
    "popularity": "Popularity",
    "minhash_lsh": "MinHash/LSH",
    "exact_knn": "Exact Jaccard kNN",
    "frequent_itemsets": "Frequent itemsets",
    "svd": "Truncated SVD",
    "svd_knn": "SVD + kNN",
}

METHOD_MARKERS = {
    "random": "x",
    "popularity": "s",
    "minhash_lsh": "o",
    "exact_knn": "D",
    "frequent_itemsets": "^",
    "svd": "v",
    "svd_knn": "<",
}

SIZE_TO_N = {"10k": 10_000, "100k": 100_000, "full": 1_000_000}
