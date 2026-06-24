import numpy as np


def recall_at_k(results, relevant, k):
    retrieved = set(results[:k])
    relevant = set(relevant)

    if len(relevant) == 0:
        return 0.0

    return len(retrieved & relevant) / len(relevant)


def precision_at_k(results, relevant, k):
    retrieved = set(results[:k])
    relevant = set(relevant)

    if k == 0:
        return 0.0

    return len(retrieved & relevant) / k


def f1_at_k(results, relevant, k):
    precision = precision_at_k(results, relevant, k)
    recall = recall_at_k(results, relevant, k)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def mrr_at_k(results, relevant, k):
    for i, doc in enumerate(results[:k]):
        if doc in relevant:
            return 1 / (i + 1)
    return 0.0


def ndcg_at_k(results, relevant, k):
    dcg = 0.0

    for i, doc in enumerate(results[:k]):
        if doc in relevant:
            dcg += 1 / np.log2(i + 2)

    ideal_dcg = sum(
        1 / np.log2(i + 2)
        for i in range(min(len(relevant), k))
    )

    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0