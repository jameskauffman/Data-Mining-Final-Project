
import numpy as np
import scipy.sparse as sp

from src.frequent_itemsets import FrequentItemsetsRecommender
from src.metrics import PAD, assert_valid_recommendations


def test_frequent_pairs():
    X = sp.csr_matrix([
        [1, 1, 1, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [0, 1, 1, 1],
    ])

    model = FrequentItemsetsRecommender(
        min_support=2,
        min_confidence=0.1
    )
    model.fit(X)

    assert 0 in model.rules
    assert any(song == 1 for song, score in model.rules[0])


def test_recommendations():
    X = sp.csr_matrix([
        [1, 1, 1, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [0, 1, 1, 1],
    ])

    model = FrequentItemsetsRecommender(
        min_support=2,
        min_confidence=0.1
    )
    model.fit(X)

    queries = sp.csr_matrix([[1, 0, 0, 0]])
    recs = model.recommend(queries, k=3)

    assert recs.shape == (1, 3)
    assert recs[0, 0] == 1
    assert_valid_recommendations(recs, queries, k=3)


def test_no_rules_returns_padding():
    X = sp.csr_matrix([
        [1, 0, 0],
        [0, 1, 0],
    ])

    model = FrequentItemsetsRecommender(min_support=3)
    model.fit(X)

    queries = sp.csr_matrix([[1, 0, 0]])
    recs = model.recommend(queries, k=3)

    assert np.all(recs == PAD)
