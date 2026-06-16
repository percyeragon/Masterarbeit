"""
Testet die volle Kombinatorik aller Pipeline-Bausteine in EINEM Prozess.

Wichtig: das ist bewusst NICHT einfach eine Schleife über
run_pipeline_experiment.py, weil das für jede Kombination einen neuen
Python-Prozess starten würde — und damit Dense-Embeddings, den KG-Graph
und das Cross-Encoder-Modell für jede der ~40 Kombinationen neu aufbauen
müsste. Hier werden alle teuren Komponenten (BM25, Dense, QE, KG, CE,
ggf. XGB) genau einmal initialisiert und dann für alle Kombinationen
wiederverwendet.

Standardmäßig: 5 Basis-Retriever (bm25, dense, rrf, alpha, xgb)
             x QE (an/aus) x KG (an/aus) x CE (an/aus) = 40 Läufe.

Platzierung: nach src/evaluation/run_pipeline_grid.py kopieren.

Beispiele:

    python -m src.evaluation.run_pipeline_grid --dataset data/processed/jobs_beir_natural
    python -m src.evaluation.run_pipeline_grid --dataset ... --bases bm25 dense
    python -m src.evaluation.run_pipeline_grid --dataset ... --skip-ce
    python -m src.evaluation.run_pipeline_grid --dataset ... --normalize-scores
"""

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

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
from src.rerank.ltr_dataset import LTRDatasetBuilder
from src.rerank.xgb_fusion import XGBFusionModel

from src.evaluation.evaluators import evaluate_model


ALL_BASES = ["bm25", "dense", "rrf", "alpha", "xgb"]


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


def main():
    parser = argparse.ArgumentParser(
        description="Volle Kombinatorik aller Pipeline-Bausteine testen."
    )

    parser.add_argument("--dataset", required=True, help="Pfad zum BEIR-Datensatz-Ordner")
    parser.add_argument(
        "--bases",
        nargs="+",
        default=ALL_BASES,
        choices=ALL_BASES,
        help="Welche Basis-Retriever einbeziehen (default: alle 5)",
    )
    parser.add_argument("--skip-qe", action="store_true", help="QE-Variante überspringen")
    parser.add_argument("--skip-kg", action="store_true", help="KG-Variante überspringen")
    parser.add_argument("--skip-ce", action="store_true", help="CE-Variante überspringen")
    parser.add_argument(
        "--normalize-scores",
        action="store_true",
        help="Candidate-Scores vor KG-Rerank normalisieren (empfohlen, sobald bm25/dense im Spiel sind)",
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.2)

    args = parser.parse_args()

    dataset_path = Path(args.dataset)

    print("Loading data...")
    corpus = load_jsonl(dataset_path / "corpus.jsonl")
    queries = load_jsonl(dataset_path / "queries.jsonl")
    qrels = load_qrels(dataset_path / "qrels" / "test.tsv")

    needs_dense = any(b in {"dense", "rrf", "alpha", "xgb"} for b in args.bases)

    # =====================================================
    # TEURE KOMPONENTEN — genau einmal bauen
    # =====================================================

    print("Initializing BM25...")
    bm25 = BM25Retriever(corpus)

    dense = None
    if needs_dense:
        print("Initializing Dense retriever...")
        dense = DenseRetriever(corpus)

    print("Initializing Query Expander...")
    query_expander = None if args.skip_qe else QueryExpander(
        bm25=bm25, corpus=corpus, doc_ids=bm25.doc_ids
    )

    kg_reranker = None
    if not args.skip_kg:
        print("Initializing KG Reranker (baut Skill-Graph, kann dauern)...")
        kg_reranker = KGReranker(corpus)

    ce_reranker = None
    if not args.skip_ce:
        print("Initializing Cross-Encoder...")
        ce_reranker = CrossEncoderReranker()

    alpha_retriever = None
    if "alpha" in args.bases:
        alpha_retriever = HybridFusionRetriever(
            bm25_retriever=bm25, dense_retriever=dense, alpha=args.alpha
        )

    xgb_retriever = None
    if "xgb" in args.bases:
        print("Building LTR dataset + training XGB model...")
        builder = LTRDatasetBuilder(bm25=bm25, dense=dense, corpus=corpus, qrels=qrels)
        X, y, group = builder.build(queries, candidate_k=50)
        model = XGBFusionModel()
        model.train(X, y, group=group)
        xgb_retriever = XGBFusionRetriever(
            bm25=bm25, dense=dense, model=model, corpus=corpus
        )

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
    # KOMBINATIONEN AUFBAUEN
    # =====================================================

    qe_options = [False] if (args.skip_qe or query_expander is None) else [False, True]
    kg_options = [False] if (args.skip_kg or kg_reranker is None) else [False, True]
    ce_options = [False] if (args.skip_ce or ce_reranker is None) else [False, True]

    combos = list(itertools.product(args.bases, qe_options, kg_options, ce_options))

    print(f"\n{len(combos)} Kombinationen werden getestet...\n")

    RESULT_DIR = Path("results") / "components"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for base, use_qe, use_kg, use_ce in combos:

        scorer = make_scorer(base)

        pipeline = ComponentPipeline(
            scorer=scorer,
            corpus=corpus,
            query_expander=query_expander if use_qe else None,
            kg_reranker=kg_reranker if use_kg else None,
            ce_reranker=ce_reranker if use_ce else None,
            candidate_k=args.candidate_k,
            normalize_before_kg=args.normalize_scores,
        )

        tag = pipeline.name
        print(f"-> {tag}")

        metrics, per_query = evaluate_model(
            pipeline.search, queries, qrels, k=args.k
        )

        rows.append({"combination": tag, **metrics})

        safe_tag = tag.replace("+", "_")
        with open(RESULT_DIR / f"{safe_tag}_per_query.json", "w", encoding="utf-8") as f:
            json.dump(per_query, f, indent=2, ensure_ascii=False)

    # =====================================================
    # SUMMARY
    # =====================================================

    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "grid_summary.csv", index=False)

    print("\n=== ALLE KOMBINATIONEN ===")
    if "nDCG@10" in df.columns:
        print(df.sort_values(by="nDCG@10", ascending=False))
    else:
        print(df)

    print(f"\nGespeichert: {RESULT_DIR / 'grid_summary.csv'}")


if __name__ == "__main__":
    main()