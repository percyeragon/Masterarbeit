import pandas as pd


def analyze_query_difficulty(models, queries, qrels, k=10):
    results = []

    model_names = list(models.keys())

    for qid, q in queries.items():

        query_text = q["text"]
        relevant = set(qrels.get(qid, {}).keys())

        hits = {}

        for name, fn in models.items():
            retrieved = fn(query_text, k)
            hits[name] = any(doc in relevant for doc in retrieved)

        # =========================
        # NEW: difficulty score
        # =========================
        solved_count = sum(hits.values())
        total_models = len(models)

        difficulty_score = 1 - (solved_count / total_models)

        results.append({
            "query_id": qid,
            "difficulty_score": difficulty_score,
            "solved_count": solved_count,
            "total_models": total_models,
            **{f"{k}_hit": int(v) for k, v in hits.items()}
        })

    return pd.DataFrame(results)