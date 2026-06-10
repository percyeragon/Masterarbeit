from tqdm import tqdm

from src.evaluation.metrics import (
    recall_at_k,
    mrr_at_k,
    ndcg_at_k
)


def evaluate_model(model_fn, queries, qrels, k=10):

    recall_scores = []
    mrr_scores = []
    ndcg_scores = []

    per_query = []

    for qid, q in tqdm(queries.items()):

        query_text = q["text"]

        relevant = set(qrels.get(qid, {}).keys())

        results = model_fn(query_text, k)

        r = recall_at_k(results, relevant, k)
        m = mrr_at_k(results, relevant, k)
        n = ndcg_at_k(results, relevant, k)

        recall_scores.append(r)
        mrr_scores.append(m)
        ndcg_scores.append(n)

        per_query.append({
            "query_id": qid,
            "recall": r,
            "mrr": m,
            "ndcg": n
        })

    return {
        f"Recall@{k}": sum(recall_scores) / len(recall_scores),
        f"MRR@{k}": sum(mrr_scores) / len(mrr_scores),
        f"nDCG@{k}": sum(ndcg_scores) / len(ndcg_scores),
    }, per_query