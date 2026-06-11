import json
import pandas as pd
from pathlib import Path

from src.retrieval.bm25_retrieval import BM25Retriever
from src.retrieval.dense_retrieval import DenseRetriever
from src.retrieval.hybrid_fusion import HybridFusionRetriever

from src.retrieval.hybrid_rrf import HybridRRF
from src.retrieval.hybrid_rrf_kg import HybridRRFKG
from src.retrieval.hybrid_rrf_ce import HybridRRFCE
from src.retrieval.hybrid_rrf_kg_ce import HybridRRFKGCE

from src.retrieval.query_expansion import QueryExpander

from src.rerank.ltr_dataset import LTRDatasetBuilder
from src.retrieval.xgb_fusion_retriever import XGBFusionRetriever
from src.rerank.xgb_fusion import XGBFusionModel

from src.evaluation.evaluators import evaluate_model
from src.evaluation.error_analysis import analyze_errors
from src.evaluation.query_difficulty import analyze_query_difficulty

from src.evaluation.plot_error_analysis import plot_error_analysis
from src.evaluation.query_difficulty_plot import plot_query_difficulty
from src.evaluation.evaluation_suite import run_all_figures

import argparse
from pathlib import Path

parser = argparse.ArgumentParser()

parser.add_argument(
    "--dataset",
    required=True,
    help="Path to BEIR dataset folder"
)

parser.add_argument(
    "--tag",
    default="default",
    help="Experiment tag (e.g. natural, keyword)"
)

args = parser.parse_args()

dataset_path = Path(args.dataset)
tag = args.tag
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

        next(f)

        for line in f:

            qid, docid, score = line.strip().split("\t")
            score = float(score)

            qrels.setdefault(qid, {})
            qrels[qid][docid] = score

    return qrels

RESULT_DIR = Path("results")
PLOT_DIR = RESULT_DIR / "plots"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# LOAD DATA
# =====================================================

print("Loading data...")

CORPUS_PATH = dataset_path / "corpus.jsonl"
QUERIES_PATH = dataset_path / "queries.jsonl"
QRELS_PATH = dataset_path / "qrels" / "test.tsv"
corpus = load_jsonl(CORPUS_PATH)
queries = load_jsonl(QUERIES_PATH)
qrels = load_qrels(QRELS_PATH)


# =====================================================
# INITIALIZE RETRIEVERS
# =====================================================

print("Initializing retrievers...")

bm25 = BM25Retriever(corpus)
dense = DenseRetriever(corpus)

query_expander = QueryExpander(
    bm25=bm25,
    corpus=corpus,
    doc_ids=bm25.doc_ids
)
hybrid_rrf = HybridRRF(
    bm25=bm25,
    dense=dense
)

hybrid_rrf_kg = HybridRRFKG(
    bm25=bm25,
    dense=dense,
    corpus=corpus
)

hybrid_rrf_ce = HybridRRFCE(
    bm25=bm25,
    dense=dense,
    corpus=corpus
)

hybrid_rrf_kg_ce = HybridRRFKGCE(
    bm25=bm25,
    dense=dense,
    corpus=corpus
)
hybrid_fusion = HybridFusionRetriever(
    bm25_retriever=bm25,
    dense_retriever=dense,
    alpha=0.2
)
# =====================================================
# INITIALIZE XGB FUSION RETRIEVER
# =====================================================

print("Initializing XGB fusion retriever...")

builder = LTRDatasetBuilder(
    bm25=bm25,
    dense=dense,
    corpus=corpus,
    qrels=qrels
)

X, y, group = builder.build(queries, candidate_k=50)

model = XGBFusionModel()
model.train(X, y, group=group)

fusion_retriever = XGBFusionRetriever(
    bm25=bm25,
    dense=dense,
    model=model,
    corpus=corpus
)

# =====================================================
# SEARCH WRAPPERS
# =====================================================

def bm25_search(query, k=10):
    return bm25.search(query, k)


def dense_search(query, k=10):
    return dense.search(query, k)


def hybrid_rrf_search(query, k=10):
    return hybrid_rrf.search(query, k)


def hybrid_rrf_kg_search(query, k=10):
    return hybrid_rrf_kg.search(query, k)


def hybrid_rrf_ce_search(query, k=10):
    return hybrid_rrf_ce.search(query, k)


def hybrid_rrf_kg_ce_search(query, k=10):
    return hybrid_rrf_kg_ce.search(query, k)

def bm25_search_qe(query, k=10):
    expanded_query = query_expander.expand(query)
    return bm25.search(expanded_query, k)

def dense_search_qe(query, k=10):
    expanded_query = query_expander.expand(query)
    return dense.search(expanded_query, k)

def hybrid_rrf_search_qe(query, k=10):
    expanded_query = query_expander.expand(query)
    return hybrid_rrf.search(expanded_query, k)

def hybrid_fusion_search(query, k=10):
    return hybrid_fusion.search(query, k)

def hybrid_fusion_search_qe(query, k=10):
    expanded_query = query_expander.expand(query)
    return hybrid_fusion.search(expanded_query, k)

def xgb_fusion_search(query, k=10):
    return fusion_retriever.search(query, k)

def xgb_fusion_search_qe(query, k=10):
    expanded_query = query_expander.expand(query)
    return fusion_retriever.search(expanded_query, k)

# =====================================================
# MODELS
# =====================================================

models = [
    ("BM25", bm25_search),
    # ("BM25+QE", bm25_search_qe),

    ("Dense", dense_search),
    # ("Dense+QE", dense_search_qe),

    ("Hybrid-RRF", hybrid_rrf_search),
    # ("Hybrid-RRF+QE", hybrid_rrf_search_qe),

    ("Hybrid-RRF+KG", hybrid_rrf_kg_search),
    # ("Hybrid-RRF+KG+QE", lambda q, k=10: hybrid_rrf_kg_search(query_expander.expand(q), k)),

    ("Hybrid-RRF+CE", hybrid_rrf_ce_search),
    # ("Hybrid-RRF+CE+QE", lambda q, k=10: hybrid_rrf_ce_search(query_expander.expand(q), k)),

    ("Hybrid-RRF+KG+CE", hybrid_rrf_kg_ce_search),
    # ("Hybrid-RRF+KG+CE+QE", lambda q, k=10: hybrid_rrf_kg_ce_search(query_expander.expand(q), k)),

    ("Hybrid-Fusion", hybrid_fusion_search),
    #("Hybrid-Fusion+QE", hybrid_fusion_search_qe),

    ("XGB-Fusion", xgb_fusion_search),
    #("XGB-Fusion+QE", xgb_fusion_search_qe)
]


# =====================================================
# RUN EVALUATION
# =====================================================

results = []

print("\nRunning evaluations...\n")

for model_name, search_fn in models:

    print(f"Evaluating {model_name} ...")

    metrics, per_query = evaluate_model(
        search_fn,
        queries,
        qrels,
        k=10
    )

    results.append({
        "model": model_name,
        **metrics
    })

    filename = (
        f"results_{model_name.lower()}"
        .replace("+", "_")
        .replace("-", "_")
        + "_per_query.json"
    )

    with open(
        RESULT_DIR / filename,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            per_query,
            f,
            indent=2,
            ensure_ascii=False
        )


# =====================================================
# RESULTS TABLE
# =====================================================

df = pd.DataFrame(results)

df.to_csv(
    RESULT_DIR / "results_summary.csv",
    index=False
)

print("\n=== FINAL RESULTS ===")
print(df)

print("\n=== SORTED BY nDCG@10 ===")
print(
    df.sort_values(
        by="nDCG@10",
        ascending=False
    )
)


# =====================================================
# ABLATION ANALYSIS
# =====================================================

baseline = df[df["model"] == "Dense"].iloc[0]

ablation_rows = []

for _, row in df.iterrows():

    ablation_rows.append({
        "model": row["model"],

        "Recall@10":
            row["Recall@10"],

        "Recall Gain":
            row["Recall@10"] -
            baseline["Recall@10"],

        "MRR@10":
            row["MRR@10"],

        "MRR Gain":
            row["MRR@10"] -
            baseline["MRR@10"],

        "nDCG@10":
            row["nDCG@10"],

        "nDCG Gain":
            row["nDCG@10"] -
            baseline["nDCG@10"]
    })

ablation_df = pd.DataFrame(ablation_rows)

ablation_df.to_csv(
    RESULT_DIR / "ablation_study.csv",
    index=False
)

print("\n=== ABLATION STUDY ===")
print(ablation_df)


# =====================================================
# ERROR ANALYSIS
# =====================================================

models_dict = {
    "BM25": bm25_search,
    "Dense": dense_search,
    "Hybrid-RRF": hybrid_rrf_search,
    "Hybrid-RRF+KG": hybrid_rrf_kg_search,
    "Hybrid-RRF+CE": hybrid_rrf_ce_search,
    "Hybrid-RRF+KG+CE": hybrid_rrf_kg_ce_search,
    "Hybrid-Fusion": hybrid_fusion_search,
    "XGB-Fusion": xgb_fusion_search,
}

error_df, summary = analyze_errors(
    models_dict,
    queries,
    qrels,
    k=10
)

error_df.to_csv(
    RESULT_DIR / "error_analysis.csv",
    index=False
)

print("\n=== ERROR ANALYSIS SUMMARY ===")
print(summary)


# =====================================================
# QUERY DIFFICULTY ANALYSIS
# =====================================================

difficulty_df = analyze_query_difficulty(
    models_dict,
    queries,
    qrels,
    k=10
)

difficulty_df.to_csv(
    RESULT_DIR / "query_difficulty.csv",
    index=False
)

print("\n=== QUERY DIFFICULTY DISTRIBUTION ===")
print(
    difficulty_df["difficulty_score"].value_counts()
)

plot_query_difficulty()


# =====================================================
# COMPONENT CONTRIBUTION
# =====================================================

print("\n=== COMPONENT CONTRIBUTIONS ===")

try:

    rrf_gain = (
        ablation_df.loc[
            ablation_df["model"] == "Hybrid-RRF",
            "nDCG Gain"
        ].values[0]
    )

    kg_gain = (
        ablation_df.loc[
            ablation_df["model"] == "Hybrid-RRF+KG",
            "nDCG Gain"
        ].values[0]
        -
        rrf_gain
    )

    ce_gain = (
        ablation_df.loc[
            ablation_df["model"] == "Hybrid-RRF+CE",
            "nDCG Gain"
        ].values[0]
        -
        rrf_gain
    )

    print(f"Fusion Gain: {rrf_gain:.4f}")
    print(f"KG Gain: {kg_gain:.4f}")
    print(f"CE Gain: {ce_gain:.4f}")

except Exception:
    pass

# =====================================================
# PLOTS
# =====================================================

run_all_figures(
    results_df=df,
    ablation_df=ablation_df,
    difficulty_df=difficulty_df,
    error_df=error_df
)

plot_error_analysis(
    csv_path=str(RESULT_DIR / "error_analysis.csv"),
    save_path=str(PLOT_DIR / "error_analysis.png")
)

plot_query_difficulty(
    csv_path=str(RESULT_DIR / "query_difficulty.csv"),
    save_path=str(PLOT_DIR / "query_difficulty.png")
)

print("\nFinished.")