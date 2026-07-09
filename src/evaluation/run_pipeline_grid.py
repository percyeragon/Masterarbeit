"""
Grid Evaluation für Retrieval Pipeline Kombinationen (sauber, single-process).

- testet alle Kombinationen aus BM25 / Dense / RRF / Alpha / XGB
- kombiniert mit QE / KG / CE
- speichert Grid-Results + Plots
"""

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from src.retrieval.bm25_retrieval import BM25Retriever
from src.retrieval.dense_retrieval import DenseRetriever
from src.retrieval.hybrid_fusion import HybridFusionRetriever
from src.retrieval.kg_reranker import KGReranker
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker
from src.retrieval.query_expansion import QueryExpander
from src.retrieval.xgb_fusion_retriever import XGBFusionRetriever

from src.retrieval.pipeline import (
    BM25Scorer,
    DenseScorer,
    RRFScorer,
    AlphaFusionScorer,
    XGBScorer,
    ComponentPipeline,
)

from src.retrieval.semantic_skill_kg import SemanticSkillKG

from src.rerank.ltr_dataset import LTRDatasetBuilder
from src.rerank.xgb_fusion import XGBFusionModel

from src.evaluation.evaluators import evaluate_model
from src.evaluation.plots import plot_metrics, plot_delta_effects, plot_heatmap, plot_radar, plot_component_importance


ALL_BASES = ["bm25", "dense", "rrf", "alpha", "xgb"]

# =====================================================
# CACHE-PFADE (konsistent zu rest_service.py)
# =====================================================
# Alle Modell-/Embedding-Caches leben unter models/. Das Verzeichnis wird
# in main() einmalig sichergestellt, bevor DenseRetriever/SemanticSkillKG
# etc. instanziiert werden -- das behebt den FileNotFoundError beim
# np.save() von dense_embeddings.npy, falls models/ noch nicht existiert.
MODELS_DIR = Path("models")
XGB_MODEL_PATH = MODELS_DIR / "xgb_fusion.json"
DENSE_CACHE_PATH = MODELS_DIR / "dense_embeddings.npy"
SEMANTIC_KG_CACHE_DIR = MODELS_DIR / "semantic_skill_cache"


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
            qrels.setdefault(qid, {})[docid] = float(score)
    return qrels


# =====================================================
# PLOTTING
# =====================================================

def plot_metrics(df, save_path):

    os.makedirs(Path(save_path).parent, exist_ok=True)

    metrics = ["Recall@10", "MRR@10", "nDCG@10"]

    df_sorted = df.sort_values("nDCG@10", ascending=False)

    models = df_sorted["model"].tolist()
    x = np.arange(len(models))
    width = 0.25

    plt.figure(figsize=(12, 6))

    for i, metric in enumerate(metrics):
        plt.bar(
            x + i * width,
            df_sorted[metric],
            width,
            label=metric
        )

    plt.xticks(x + width, models, rotation=45, ha="right")
    plt.ylabel("Score")
    plt.title("Retrieval Pipeline Comparison")
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved plot: {save_path}")


# =====================================================
# MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", required=True)
    parser.add_argument("--bases", nargs="+", default=ALL_BASES)
    parser.add_argument("--skip-qe", action="store_true")
    parser.add_argument("--skip-kg", action="store_true")
    parser.add_argument("--skip-ce", action="store_true")
    parser.add_argument("--normalize-scores", action="store_true")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument(
        "--use-cached-xgb",
        action="store_true",
        help="Falls gesetzt und XGB_MODEL_PATH existiert, wird das bereits "
             "trainierte XGB-Modell geladen statt neu zu trainieren.",
    )

    args = parser.parse_args()

    dataset_path = Path(args.dataset)

    # Modell-/Embedding-Cache-Verzeichnis sicherstellen (behebt
    # FileNotFoundError beim np.save() von dense_embeddings.npy etc.)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SEMANTIC_KG_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    corpus = load_jsonl(dataset_path / "corpus.jsonl")
    queries = load_jsonl(dataset_path / "queries.jsonl")
    qrels = load_qrels(dataset_path / "qrels" / "test.tsv")

    needs_dense = any(b in {"dense", "rrf", "alpha", "xgb"} for b in args.bases)

    # =====================================================
    # COMPONENTS (ONCE)
    # =====================================================

    print("Initializing BM25...")
    bm25 = BM25Retriever(corpus)

    print("Initializing Dense Retriever (cache:", DENSE_CACHE_PATH, ")...")
    dense = DenseRetriever(corpus, cache_path=DENSE_CACHE_PATH) if needs_dense else None

    query_expander = None
    if not args.skip_qe:
        query_expander = QueryExpander(
            bm25=bm25,
            corpus=corpus,
            doc_ids=bm25.doc_ids
        )

    print("Initializing Semantic Skill KG (cache:", SEMANTIC_KG_CACHE_DIR, ")...")
    kg = SemanticSkillKG(corpus, cache_dir=str(SEMANTIC_KG_CACHE_DIR))
    kg_reranker = KGReranker(corpus, kg) if not args.skip_kg else None
    ce_reranker = CrossEncoderReranker() if not args.skip_ce else None

    alpha_retriever = None
    if "alpha" in args.bases:
        alpha_retriever = HybridFusionRetriever(
            bm25_retriever=bm25,
            dense_retriever=dense,
            alpha=args.alpha
        )

    xgb_retriever = None
    if "xgb" in args.bases:
        model = XGBFusionModel()

        if args.use_cached_xgb and XGB_MODEL_PATH.exists():
            print(f"Loading cached XGB model from {XGB_MODEL_PATH} ...")
            model.load(XGB_MODEL_PATH)
        else:
            print("Training XGB...")
            builder = LTRDatasetBuilder(
                bm25=bm25,
                dense=dense,
                corpus=corpus,
                qrels=qrels
            )
            X, y, group = builder.build(queries, candidate_k=50)

            model.train(X, y, group=group)

            print(f"Saving XGB model to {XGB_MODEL_PATH} ...")
            model.save(XGB_MODEL_PATH)

        xgb_retriever = XGBFusionRetriever(
            bm25=bm25,
            dense=dense,
            model=model,
            corpus=corpus
        )

    # =====================================================
    # SCORERS
    # =====================================================

    def make_scorer(base):
        if base == "bm25":
            return BM25Scorer(bm25)
        if base == "dense":
            return DenseScorer(dense)
        if base == "rrf":
            return RRFScorer(bm25, dense)
        if base == "alpha":
            return AlphaFusionScorer(alpha_retriever)
        if base == "xgb":
            return XGBScorer(xgb_retriever)
        raise ValueError(base)

    # =====================================================
    # COMBINATIONS
    # =====================================================

    qe_opts = [False] if (args.skip_qe or query_expander is None) else [False, True]
    kg_opts = [False] if (args.skip_kg or kg_reranker is None) else [False, True]
    ce_opts = [False] if (args.skip_ce or ce_reranker is None) else [False, True]

    combos = list(itertools.product(args.bases, qe_opts, kg_opts, ce_opts))

    print(f"\nRunning {len(combos)} combinations...\n")

    RESULT_DIR = Path("results/components")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    # =====================================================
    # EVAL LOOP
    # =====================================================

    for base, use_qe, use_kg, use_ce in combos:

        pipeline = ComponentPipeline(
            scorer=make_scorer(base),
            corpus=corpus,
            query_expander=query_expander if use_qe else None,
            kg_reranker=kg_reranker if use_kg else None,
            ce_reranker=ce_reranker if use_ce else None,
            candidate_k=args.candidate_k,
            normalize_before_kg=args.normalize_scores,
        )

        tag = pipeline.name
        print("->", tag)

        metrics, per_query = evaluate_model(
            pipeline.search,
            queries,
            qrels,
            k=args.k
        )

        rows.append({
            "model": tag,
            **metrics
        })

        safe = tag.replace("+", "_")
        with open(RESULT_DIR / f"{safe}.json", "w") as f:
            json.dump(per_query, f, indent=2)

    # =====================================================
    # SUMMARY
    # =====================================================

    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "grid_summary.csv", index=False)

    # wichtig für stabile Plots
    df["model"] = df["model"].astype(str)

    print("\n=== RESULTS ===")
    print(df.sort_values("nDCG@10", ascending=False))

    # =====================================================
    # PLOTS
    # =====================================================

    plot_metrics(
        df,
        save_path=str(RESULT_DIR / "grid_plot_grouped.png")
    )

    plot_delta_effects(
        df,
        save_path=str(RESULT_DIR / "grid_plot_delta.png")
    )

    plot_heatmap(
        df,
        save_path=str(RESULT_DIR / "grid_plot_heatmap.png")
    )

    plot_radar(
        df,
        save_path=str(RESULT_DIR / "grid_plot_radar.png")
    )   

    print("\nAll plots generated.")



if __name__ == "__main__":
    main()