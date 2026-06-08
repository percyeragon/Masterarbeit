import numpy as np

def recall_at_k(results, relevant, k):
    return int(any(r in relevant for r in results[:k]))


def mrr_at_k(results, relevant, k):
    for i, doc in enumerate(results[:k]):
        if doc in relevant:
            return 1 / (i + 1)
    return 0


def ndcg_at_k(results, relevant, k):
    dcg = 0
    for i, doc in enumerate(results[:k]):
        if doc in relevant:
            dcg += 1 / np.log2(i + 2)

    ideal_dcg = sum(
        1 / np.log2(i + 2)
        for i in range(min(len(relevant), k))
    )

    return dcg / ideal_dcg if ideal_dcg > 0 else 0