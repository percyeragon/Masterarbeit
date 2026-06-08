import json
import pandas as pd
from pathlib import Path
import os

from retrieval.bm25_retrieval import BM25Retriever
from retrieval.dense_retrieval import DenseRetriever
from retrieval.hybrid_retrieval import HybridRetriever
from retrieval.hybrid_with_kg import HybridWithKG

from error_analysis import analyze_errors

from evaluators import evaluate_model
from plots import plot_metrics
from plot_error_analysis import plot_error_analysis
from query_difficulty import analyze_query_difficulty
from query_difficulty_plot import plot_query_difficulty


# =====================================================
# DATA LOADING
# =====================================================

def load_jsonl(path):
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            data[item["_id"]] = item
    return data


def load_qrels(path):
    qrels = {}
    with open(path, "r", encoding="utf-8") as f:
        next(f)  # skip header
        for line in f:
            qid, docid, _ = line.strip().split("\t")
            qrels.setdefault(qid, {})
            qrels[qid][docid] = 1
    return qrels


# Pfade anpassen falls nötig
CORPUS_PATH = "../../data/processed/jobs_beir_natural/corpus.jsonl"
QUERIES_PATH = "../../data/processed/jobs_beir_natural/queries.jsonl"
QRELS_PATH = "../../data/processed/jobs_beir_natural/qrels/test.tsv"
RESULT_DIR = Path("results")
PLOT_DIR = RESULT_DIR / "plots"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


print("Loading data...")
corpus = load_jsonl(CORPUS_PATH)
queries = load_jsonl(QUERIES_PATH)
qrels = load_qrels(QRELS_PATH)


# =====================================================
# INIT RETRIEVERS
# =====================================================

print("Initializing retrievers...")

bm25 = BM25Retriever(corpus)
dense = DenseRetriever(corpus)
hybrid = HybridRetriever(bm25, dense)
hybrid_with_kg = HybridWithKG(bm25, dense, corpus)


# =====================================================
# WRAPPERS (einheitliche API für evaluator)
# =====================================================

def bm25_search(query, k=10):
    return bm25.search(query, k)


def dense_search(query, k=10):
    return dense.search(query, k)


def hybrid_search(query, k=10):
    return hybrid.search(query, k)

def hybrid_with_kg_search(query, k=10):
    return hybrid_with_kg.search(query, k)


# =====================================================
# MODELS
# =====================================================

models = [
    ("BM25", bm25_search),
    ("Dense", dense_search),
    ("Hybrid", hybrid_search),
    ("Hybrid+KG", hybrid_with_kg_search)
]


# =====================================================
# RUN EXPERIMENTS
# =====================================================

results = []

print("\nRunning evaluations...\n")

for name, fn in models:

    metrics, per_query = evaluate_model(
        fn,
        queries,
        qrels,
        k=10
    )

    results.append({
        "model": name,
        **metrics
    })

    # optional: per-query results speichern
    with open(RESULT_DIR / f"results_{name.lower()}_per_query.json", "w", encoding="utf-8") as f:
        json.dump(per_query, f, indent=2)


# =====================================================
# SAVE SUMMARY
# =====================================================

df = pd.DataFrame(results)

df.to_csv(RESULT_DIR / "results_summary.csv", index=False)

print("\n=== FINAL RESULTS ===")
print(df)


# =====================================================
# PLOTS
# =====================================================

plot_metrics(df)



# =====================================================
# PLOTS
# =====================================================


models_dict = {
    "BM25": bm25_search,
    "Dense": dense_search,
    "Hybrid": hybrid_search,
    "Hybrid+KG": hybrid_with_kg_search
}

error_df, summary = analyze_errors(models_dict, queries, qrels, k=10)

print("\n=== ERROR ANALYSIS SUMMARY ===")
print(summary)

error_df.to_csv("results/error_analysis.csv", index=False)

plot_error_analysis()

df_difficulty = analyze_query_difficulty(models_dict, queries, qrels, k=10)

df_difficulty.to_csv(
    "results/query_difficulty.csv",
    index=False
)

print("\n=== QUERY DIFFICULTY DISTRIBUTION ===")
print(df_difficulty["difficulty"].value_counts())

plot_query_difficulty()