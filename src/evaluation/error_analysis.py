import pandas as pd
from collections import defaultdict


def analyze_errors(models, queries, qrels, k=10, winner_priority=None):
    """
    models: dict
        {"BM25": fn, "Dense": fn, "HybridSparse": fn, "HybridDense": fn, ...}

    winner_priority: list
        Reihenfolge der Gewinner-Priorität, z.B.
        ["HybridKG", "Hybrid", "Dense", "BM25"]
    """

    if winner_priority is None:
        # Fallback: einfach Einfügereihenfolge der models (Python 3.7+ stabil)
        winner_priority = list(models.keys())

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
        # WINNER LOGIC (GENERALIZED)
        # =========================
        winner = "None"

        for model_name in winner_priority:
            if hits.get(model_name, False):
                winner = model_name
                break

        row["winner"] = winner
        model_wins[winner] += 1

        results.append(row)

    df = pd.DataFrame(results)

    # =========================
    # SUMMARY (DYNAMIC)
    # =========================
    summary = {f"{name}_wins": model_wins[name] for name in models.keys()}
    summary["No_model_found"] = model_wins["None"]
    summary["Total_queries"] = len(queries)

    return df, summary