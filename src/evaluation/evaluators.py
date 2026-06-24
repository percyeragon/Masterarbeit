from tqdm import tqdm

from src.evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    f1_at_k,
    mrr_at_k,
    ndcg_at_k
)


def evaluate_model(model_fn, queries, qrels, k=10):

    recall_scores = []
    precision_scores = []
    f1_scores = []
    mrr_scores = []
    ndcg_scores = []

    per_query = []

    for qid, q in tqdm(queries.items()):

        query_text = q["text"]

        relevant = set(qrels.get(qid, {}).keys())

        results = model_fn(query_text, k)

        r = recall_at_k(results, relevant, k)
        p = precision_at_k(results, relevant, k)
        f1 = f1_at_k(results, relevant, k)
        m = mrr_at_k(results, relevant, k)
        n = ndcg_at_k(results, relevant, k)

        recall_scores.append(r)
        precision_scores.append(p)
        f1_scores.append(f1)
        mrr_scores.append(m)
        ndcg_scores.append(n)

        per_query.append({
            "query_id": qid,
            "precision": p,
            "recall": r,
            "f1": f1,
            "mrr": m,
            "ndcg": n
        })

    return {
        f"Precision@{k}": sum(precision_scores) / len(precision_scores),
        f"Recall@{k}": sum(recall_scores) / len(recall_scores),
        f"F1@{k}": sum(f1_scores) / len(f1_scores),
        f"MRR@{k}": sum(mrr_scores) / len(mrr_scores),
        f"nDCG@{k}": sum(ndcg_scores) / len(ndcg_scores),
    }, per_query