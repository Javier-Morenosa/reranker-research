import math

from reranker.metrics import average_precision_at_k, mrr, ndcg_at_k, recall_at_k


def test_ndcg_rewards_relevant_documents_at_the_top():
    relevant = {1, 2}
    assert ndcg_at_k([1, 2, 3], relevant, k=3) == 1.0
    assert ndcg_at_k([3, 2, 1], relevant, k=3) < 1.0


def test_recall_and_mrr():
    relevant = {2, 4}
    ranked = [1, 2, 3, 4]
    assert recall_at_k(ranked, relevant, k=2) == 0.5
    assert mrr(ranked, relevant) == 0.5
    assert mrr(ranked, relevant, k=1) == 0.0


def test_average_precision_and_empty_relevance():
    assert math.isclose(average_precision_at_k([1, 2, 3], {2}, k=3), 0.5)
    assert ndcg_at_k([1, 2], set(), k=2) == 0.0
    assert recall_at_k([1, 2], set(), k=2) == 0.0