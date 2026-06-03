import math

from retrievalbench.scoring.ir_metrics import (
    average_precision,
    compute_metric,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

RELEVANT = {"a": 2, "b": 1, "c": 1}


def test_recall():
    assert recall_at_k(["a", "b", "x"], RELEVANT, 3) == 2 / 3
    assert recall_at_k(["x", "y"], RELEVANT, 5) == 0.0
    assert recall_at_k(["a", "b", "c"], RELEVANT, 5) == 1.0


def test_precision():
    assert precision_at_k(["a", "x", "b"], RELEVANT, 2) == 0.5
    assert precision_at_k([], RELEVANT, 0) == 0.0


def test_hit_rate():
    assert hit_rate_at_k(["x", "a"], RELEVANT, 5) == 1.0
    assert hit_rate_at_k(["x", "y"], RELEVANT, 5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "a", "b"], RELEVANT, 5) == 0.5
    assert reciprocal_rank(["x", "y"], RELEVANT, 5) == 0.0


def test_average_precision():
    # relevant at ranks 1 and 3 -> (1/1 + 2/3) / min(3,3)
    ap = average_precision(["a", "x", "b"], RELEVANT, 3)
    assert math.isclose(ap, (1.0 + 2 / 3) / 3)


def test_ndcg_perfect_is_one():
    ranking = ["a", "b", "c"]
    assert math.isclose(ndcg_at_k(ranking, RELEVANT, 3), 1.0)


def test_ndcg_worse_ordering_is_lower():
    good = ndcg_at_k(["a", "b", "c"], RELEVANT, 3)
    bad = ndcg_at_k(["c", "b", "a"], RELEVANT, 3)
    assert bad < good


def test_compute_metric_parses_at_k():
    assert compute_metric("recall@2", ["a", "b", "c"], RELEVANT, 10) == recall_at_k(
        ["a", "b", "c"], RELEVANT, 2
    )


def test_compute_metric_unknown_raises():
    try:
        compute_metric("bogus", ["a"], RELEVANT, 5)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
