"""
Grid Evaluation für Retrieval Pipeline Kombinationen (sauber, single-process).

- testet alle Kombinationen aus BM25 / Dense / RRF / Alpha / XGB
- kombiniert mit Preprocessing / QE / KG / CE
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

# --- Query-Preprocessing-Komponenten -------------------------------
# Identische Komponenten/Reihenfolge wie im /search-Endpoint von
# rest_service.py.
from src.retrieval.spell_correction import SpellCorrector
from src.retrieval.abbreviation_expansion import AbbreviationExpander
from src.retrieval.spelling_variants import SpellingVariantNormalizer
from src.retrieval.behoerden_normalizer import BehoerdenNormalizer
from src.retrieval.compound_splitter import CompoundSplitter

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
from src.evaluation.plots import (
    plot_metrics,
    plot_delta_effects,
    plot_heatmap,
    plot_radar,
    plot_component_importance,
    plot_top_n_ranking,
    plot_metric_correlation,
    plot_precision_recall_scatter,
    plot_metric_distribution,
    plot_ablation_stacked,
    plot_preprocessing_gain,
    plot_win_loss_distribution,
    plot_significance,
    plot_pareto_complexity,
)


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

# Preprocessing-Konfigs (identisch zu rest_service.py)
ABBREVIATION_CONFIG_PATH = Path("config/abbreviations.json")
VARIANT_CONFIG_PATH = Path("config/spelling_variants.json")
BEHOERDEN_CONFIG_PATH = Path("config/behoerdensprache.json")
COMPOUND_DICT_PATH = Path("config/compound_dictionary.json")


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
# QUERY PREPROCESSING
# =====================================================
# Reihenfolge und Methodennamen 1:1 wie im /search-Endpoint von
# rest_service.py: spell_corrector.correct() und
# abbreviation_expander.expand() haben eine andere Signatur als die
# übrigen drei Komponenten (expand_query()) -- alle liefern aber
# (neuer_text, wurde_veraendert: bool), daher hier über Callables
# vereinheitlicht statt über ein gemeinsames Interface.
#
# Reihenfolge: Rechtschreibkorrektur -> Abkürzungen -> Behördensprache
# -> Schreibvarianten -> Komposita-Splitting.

class QueryPreprocessor:

    def __init__(self, steps):
        """steps: Liste von (name: str, fn: Callable[[str], tuple[str, bool]])"""
        self.steps = steps

    def preprocess(self, text):
        applied = []
        current = text
        for name, step_fn in self.steps:
            current, was_applied = step_fn(current)
            if was_applied:
                applied.append(name)
        return current, applied

    def preprocess_queries(self, queries: dict) -> dict:
        """Gibt ein neues queries-dict mit vorverarbeitetem 'text' zurück.
        Der Originaltext bleibt unter '_original_text' erhalten, die
        angewendeten Schritte unter '_preprocessing_applied' -- praktisch
        fürs Debugging / für den per_query Export.
        """
        out = {}
        for qid, item in queries.items():
            new_item = dict(item)
            processed_text, applied = self.preprocess(item["text"])
            new_item["text"] = processed_text
            new_item["_original_text"] = item["text"]
            new_item["_preprocessing_applied"] = applied
            out[qid] = new_item
        return out


def build_query_preprocessor(corpus: dict) -> QueryPreprocessor:
    spell_corrector = SpellCorrector(corpus)
    abbreviation_expander = AbbreviationExpander(
        custom_path=ABBREVIATION_CONFIG_PATH if ABBREVIATION_CONFIG_PATH.exists() else None
    )
    behoerden_normalizer = BehoerdenNormalizer(
        custom_path=BEHOERDEN_CONFIG_PATH if BEHOERDEN_CONFIG_PATH.exists() else None
    )
    variant_normalizer = SpellingVariantNormalizer(
        custom_path=VARIANT_CONFIG_PATH if VARIANT_CONFIG_PATH.exists() else None
    )
    compound_splitter = CompoundSplitter(
        corpus,
        custom_path=COMPOUND_DICT_PATH if COMPOUND_DICT_PATH.exists() else None,
    )

    steps = [
        ("spelling_correction", spell_corrector.correct),
        ("abbreviation_expansion", abbreviation_expander.expand),
        ("behoerdensprache_expansion", behoerden_normalizer.expand_query),
        ("spelling_variant_normalization", variant_normalizer.expand_query),
        ("compound_splitting", compound_splitter.expand_query),
    ]
    return QueryPreprocessor(steps)


# =====================================================
# PER-QUERY NORMALISIERUNG
# =====================================================

def normalize_per_query(per_query, k):
    """evaluate_model() liefert per_query als LISTE von Dicts mit kurzen,
    kleingeschriebenen Keys ('query_id'/'precision'/'recall'/'f1'/'mrr'/
    'ndcg'). plot_win_loss_distribution() und plot_significance() indizieren
    aber direkt per per_query[qid][metric] und erwarten dieselben
    Metric-Labels wie im Summary-DataFrame (z.B. 'nDCG@10').

    Ohne diese Normalisierung schlägt set(per_query) in
    plot_win_loss_distribution mit einem TypeError fehl, weil über eine
    Liste von (unhashbaren) Dicts statt über Dict-Keys iteriert wird --
    und selbst danach würde metric="nDCG@10" mit einem KeyError
    fehlschlagen, weil die per-Query-Items nur "ndcg" kennen.

    Wandelt die Liste daher in ein {qid: {"Precision@10": ..., ...}}-Dict um.
    """
    rename = {
        "precision": f"Precision@{k}",
        "recall": f"Recall@{k}",
        "f1": f"F1@{k}",
        "mrr": f"MRR@{k}",
        "ndcg": f"nDCG@{k}",
    }
    return {
        item["query_id"]: {
            rename.get(key, key): value
            for key, value in item.items()
            if key != "query_id"
        }
        for item in per_query
    }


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
    parser.add_argument("--skip-preprocessing", action="store_true")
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
    qrels_train = load_qrels(dataset_path / "qrels" / "train.tsv")
    qrels_test = load_qrels(dataset_path / "qrels" / "test.tsv")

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

    query_preprocessor = None
    preprocessed_queries = None
    if not args.skip_preprocessing:
        print("Initializing Query Preprocessing (Spell Correction, "
              "Abbreviation Expansion, Spelling Variants, Behörden-Normalisierung)...")
        query_preprocessor = build_query_preprocessor(corpus)
        preprocessed_queries = query_preprocessor.preprocess_queries(queries)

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
                qrels=qrels_train
            )
            train_queries = {qid: q for qid, q in queries.items() if qid in qrels_train}
            X, y, group = builder.build(train_queries, candidate_k=50)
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

    pp_opts = [False] if (args.skip_preprocessing or query_preprocessor is None) else [False, True]
    qe_opts = [False] if (args.skip_qe or query_expander is None) else [False, True]
    kg_opts = [False] if (args.skip_kg or kg_reranker is None) else [False, True]
    ce_opts = [False] if (args.skip_ce or ce_reranker is None) else [False, True]

    combos = list(itertools.product(args.bases, pp_opts, qe_opts, kg_opts, ce_opts))

    print(f"\nRunning {len(combos)} combinations...\n")

    RESULT_DIR = Path("results/components")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    per_query_by_tag = {}

    # =====================================================
    # EVAL LOOP
    # =====================================================

    for base, use_pp, use_qe, use_kg, use_ce in combos:

        active_queries = preprocessed_queries if use_pp else queries

        pipeline = ComponentPipeline(
            scorer=make_scorer(base),
            corpus=corpus,
            query_expander=query_expander if use_qe else None,
            kg_reranker=kg_reranker if use_kg else None,
            ce_reranker=ce_reranker if use_ce else None,
            candidate_k=args.candidate_k,
            normalize_before_kg=args.normalize_scores,
        )

        tag = pipeline.name + ("+pp" if use_pp else "")
        print("->", tag)

        metrics, per_query = evaluate_model(
            pipeline.search,
            active_queries,
            qrels_test,
            k=args.k
        )

        # per_query kommt aus evaluate_model als Liste von Dicts mit
        # kurzen Metric-Namen ('ndcg' statt 'nDCG@10') -- für die Plots
        # unten (win/loss, significance) auf {qid: {...}} mit den
        # Summary-Metric-Labels normalisieren. Siehe normalize_per_query().
        per_query_normalized = normalize_per_query(per_query, args.k)

        rows.append({
            "model": tag,
            "pp": use_pp,
            "qe": use_qe,
            "kg": use_kg,
            "ce": use_ce,
            **metrics
        })

        per_query_by_tag[tag] = per_query_normalized

        safe = tag.replace("+", "_")
        with open(RESULT_DIR / f"{safe}.json", "w") as f:
            json.dump(per_query_normalized, f, indent=2)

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

    plot_top_n_ranking(
        df,
        metric="nDCG@10",
        top_n=10,
        save_path=str(RESULT_DIR / "grid_plot_top10_ndcg.png")
    )

    plot_metric_correlation(
        df,
        save_path=str(RESULT_DIR / "grid_plot_metric_correlation.png")
    )

    plot_precision_recall_scatter(
        df,
        save_path=str(RESULT_DIR / "grid_plot_precision_recall_scatter.png")
    )

    plot_metric_distribution(
        df,
        save_path=str(RESULT_DIR / "grid_plot_metric_distribution.png")
    )

    # component_importance und ablation_stacked benötigen die booleschen
    # pp/qe/kg/ce-Spalten, die oben beim Bauen der rows mit aufgenommen wurden
    plot_component_importance(
        df,
        save_path=str(RESULT_DIR / "grid_plot_component_importance.png")
    )

    for metric in ["Precision@10", "Recall@10", "F1@10", "MRR@10", "nDCG@10"]:
        plot_ablation_stacked(
            df,
            metric=metric,
            save_path=str(RESULT_DIR / f"grid_plot_ablation_stacked_{metric.replace('@', '_')}.png")
        )

    # =====================================================
    # NEUE PLOTS
    # =====================================================

    plot_preprocessing_gain(
        df,
        metric="nDCG@10",
        save_path=str(RESULT_DIR / "grid_plot_pp_gain.png")
    )

    plot_pareto_complexity(
        df,
        metric="nDCG@10",
        save_path=str(RESULT_DIR / "grid_plot_pareto.png")
    )

    # Baseline = reines bm25 ohne jeden Modifier (falls in den Kombinationen enthalten)
    baseline_tag = "bm25" if "bm25" in per_query_by_tag else df.sort_values("nDCG@10").iloc[0]["model"]
    best_tag = df.sort_values("nDCG@10", ascending=False).iloc[0]["model"]

    if baseline_tag in per_query_by_tag and best_tag in per_query_by_tag and baseline_tag != best_tag:
        plot_win_loss_distribution(
            baseline_per_query=per_query_by_tag[baseline_tag],
            model_per_query=per_query_by_tag[best_tag],
            metric="nDCG@10",
            baseline_name=baseline_tag,
            model_name=best_tag,
            save_path=str(RESULT_DIR / "grid_plot_win_loss.png")
        )

        plot_significance(
            baseline_per_query=per_query_by_tag[baseline_tag],
            model_per_query=per_query_by_tag[best_tag],
            metric="nDCG@10",
            baseline_name=baseline_tag,
            model_name=best_tag,
            save_path=str(RESULT_DIR / "grid_plot_significance.png")
        )
    else:
        print(
            "[WARN] Baseline oder bestes Modell nicht in per_query_by_tag gefunden — Win/Loss & Signifikanz übersprungen")


    print("\nAll plots generated.")



if __name__ == "__main__":
    main()