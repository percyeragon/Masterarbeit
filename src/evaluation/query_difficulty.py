import pandas as pd


def analyze_query_difficulty(models, queries, qrels, k=10):

    results = []

    for qid, q in queries.items():

        query_text = q["text"]
        relevant = set(qrels.get(qid, {}).keys())

        hits = {}

        # =========================
        # MODEL RESULTS
        # =========================
        for name, fn in models.items():

            retrieved = fn(query_text, k)

            hits[name] = any(doc in relevant for doc in retrieved)

        # =========================
        # DIFFICULTY RULES
        # =========================

        if hits["BM25"]:
            difficulty = "easy"

        elif hits["Dense"]:
            difficulty = "medium"

        elif hits["Hybrid"]:
            difficulty = "hard"

        elif hits["Hybrid+KG"]:
            difficulty = "super hard"

        else:
            difficulty = "unsolved"

        results.append({
            "query_id": qid,
            "BM25_hit": int(hits["BM25"]),
            "Dense_hit": int(hits["Dense"]),
            "Hybrid_hit": int(hits["Hybrid"]),
            "Hybrid+KG_hit": int(hits["Hybrid+KG"]),
            "difficulty": difficulty
        })

    return pd.DataFrame(results)