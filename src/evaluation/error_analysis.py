import pandas as pd
from collections import defaultdict


def analyze_errors(models, queries, qrels, k=10):
    """
    models: dict
        {"BM25": fn, "Dense": fn, "Hybrid": fn, "Hybrid+KG": fn}
    """

    results = []
    model_wins = defaultdict(int)

    for qid, q in queries.items():

        query_text = q["text"]
        relevant = set(qrels.get(qid, {}).keys())

        row = {
            "query_id": qid,
            "relevant_count": len(relevant)
        }

        hits = {}

        # =========================
        # CHECK EACH MODEL
        # =========================
        for name, fn in models.items():

            retrieved = fn(query_text, k)

            hit = any(doc in relevant for doc in retrieved)

            hits[name] = hit

            row[f"{name}_hit"] = int(hit)

        # =========================
        # WINNER LOGIC
        # =========================
        if hits["Hybrid"]:
            winner = "Hybrid"
        elif hits["Dense"]:
            winner = "Dense"
        elif hits["BM25"]:
            winner = "BM25"
        elif hits.get("Hybrid+KG"):
            winner = "Hybrid+KG"
        else:
            winner = "None"

        row["winner"] = winner
        model_wins[winner] += 1

        results.append(row)

    df = pd.DataFrame(results)

    summary = {
        "BM25_wins": model_wins["BM25"],
        "Dense_wins": model_wins["Dense"],
        "Hybrid_wins": model_wins["Hybrid"],
        "Hybrid+KG_wins": model_wins["Hybrid+KG"],
        "No_model_found": model_wins["None"],
        "Total_queries": len(queries)
    }

    return df, summary