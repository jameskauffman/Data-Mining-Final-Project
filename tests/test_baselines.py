import numpy as np
import pytest
import scipy.sparse as sp

from src.baselines import PopularityRecommender, RandomRecommender, make_recommender
from src.metrics import PAD


def _csr(rows):
    X = sp.csr_matrix(np.array(rows, dtype=np.float32))
    X.sort_indices()
    return X


def test_popularity_recommender_uses_training_column_sums():
    X_train = _csr(
        [
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [1, 0, 0, 1],
        ]
    )
    queries = _csr([[1, 0, 0, 0]])

    model = PopularityRecommender()
    model.fit(X_train)
    recs = model.recommend(queries, k=3)

    assert recs.shape == (1, 3)
    assert recs[0].tolist() == [1, 2, 3]


def test_popularity_recommender_pads_with_minus_one():
    X_train = _csr([[1, 0], [0, 1]])
    queries = _csr([[1, 0]])

    model = PopularityRecommender()
    model.fit(X_train)
    recs = model.recommend(queries, k=3)

    assert recs[0].tolist() == [1, PAD, PAD]


def test_random_recommender_is_seeded_and_excludes_query_tracks():
    X_train = _csr([[1, 1, 1, 1, 1]])
    queries = _csr([[1, 0, 1, 0, 0]])

    model = RandomRecommender(seed=2026)
    model.fit(X_train)
    a = model.recommend(queries, k=3)
    b = model.recommend(queries, k=3)

    assert np.array_equal(a, b)
    assert set(a[0].tolist()) == {1, 3, 4}


def test_make_recommender_factory():
    assert make_recommender("popularity").name == "popularity"
    assert make_recommender("random").name == "random"
    with pytest.raises(ValueError):
        make_recommender("unknown")
