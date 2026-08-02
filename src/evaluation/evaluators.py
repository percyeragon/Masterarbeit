from tqdm import tqdm

from src.evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    f1_at_k,
    mrr_at_k,
    ndcg_at_k
)


def evaluate_model(model_fn, queries, qrels, k=10, collect_rankings=False, ranking_top_n=5):

    recall_scores = []
    precision_scores = []
    f1_scores = []
    mrr_scores = []
    ndcg_scores = []

    per_query = []

    for qid, q in tqdm(queries.items()):

        query_text = q["text"]

        relevant = set(qrels.get(qid, {}).keys())

        if collect_rankings:
            results = model_fn(query_text, k, return_scores=True)
        else:
            results = model_fn(query_text, k)

        if results and isinstance(results[0], tuple):
            retrieved = [doc_id for doc_id, _ in results]
        else:
            retrieved = results

        r = recall_at_k(retrieved, relevant, k)
        p = precision_at_k(retrieved, relevant, k)
        f1 = f1_at_k(retrieved, relevant, k)
        m = mrr_at_k(retrieved, relevant, k)
        n = ndcg_at_k(retrieved, relevant, k)

        recall_scores.append(r)
        precision_scores.append(p)
        f1_scores.append(f1)
        mrr_scores.append(m)
        ndcg_scores.append(n)

        row = {
            "query_id": qid,
            "query_text": q.get("text", ""),
            "original_query_text": q.get("_original_text", q.get("text", "")),
            "precision": p,
            "recall": r,
            "f1": f1,
            "mrr": m,
            "ndcg": n
        }

        if collect_rankings:
            row["top_hits"] = [
                {
                    "rank": rank + 1,
                    "doc_id": doc_id,
                    "score": float(score),
                }
                for rank, (doc_id, score) in enumerate(results[:ranking_top_n])
            ]

        per_query.append(row)

    return {
        f"Precision@{k}": sum(precision_scores) / len(precision_scores),
        f"Recall@{k}": sum(recall_scores) / len(recall_scores),
        f"F1@{k}": sum(f1_scores) / len(f1_scores),
        f"MRR@{k}": sum(mrr_scores) / len(mrr_scores),
        f"nDCG@{k}": sum(ndcg_scores) / len(ndcg_scores),
    }, per_query