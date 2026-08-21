"""
Grid Evaluation für Retrieval Pipeline Kombinationen (sauber, single-process).

- testet alle Kombinationen aus BM25 / Dense / RRF / Alpha / XGB
- kombiniert mit Preprocessing / QE / KG / CE
- Preprocessing wird stufenweise (kumulativ) angewendet statt als einzelnes
  An/Aus-Flag, sodass der Beitrag jeder einzelnen Komponente sichtbar wird
- Evaluation läuft für mehrere k-Werte gleichzeitig (Default: 10 und 100)
- speichert Grid-Results + Plots
"""

import argparse
import itertools
import json
from typing import Dict, List, Tuple, Callable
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
from src.retrieval.query_embedding_cache import QueryEmbeddingCache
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
ALL_BASES = ["bm25", "dense", "rrf", "alpha", "xgb"]

# =====================================================
# CACHE-PFADE (konsistent zu rest_service.py)
# =====================================================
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
# METRIC-LABELS (k-abhängig)
# =====================================================

def metric_labels(k: int) -> Dict[str, str]:
    return {
        "precision": f"Precision@{k}",
        "recall": f"Recall@{k}",
        "f1": f"F1@{k}",
        "mrr": f"MRR@{k}",
        "ndcg": f"nDCG@{k}",
    }


# =====================================================
# QUERY PREPROCESSING (jetzt stufenweise/kumulativ)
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
#
# WICHTIG: Vorher wurde Preprocessing nur als ein einziges An/Aus-Flag
# ("pp") ausgewertet, sodass der Grid nicht zeigen konnte, welcher der
# fünf Preprocessing-Schritte wie viel zur nDCG/Recall-Verbesserung
# beiträgt (bekannter Gap). Jetzt wird für jede Stufe 0..5 ein eigener,
# vorverarbeiteter Query-Satz gebaut: Stufe 0 = keine Vorverarbeitung
# (Baseline), Stufe n = die ersten n Schritte kumulativ angewendet,
# Stufe 5 = vollständige Pipeline.

PP_STEP_ORDER: List[str] = [
    "spelling_correction",
    "abbreviation_expansion",
    "behoerdensprache_expansion",
    "spelling_variant_normalization",
    "compound_splitting",
]

# Stufen-Label wie in der Ergebnistabelle der Thesis (tab:preprocessing-gain)
PP_STAGE_LABELS: List[str] = [
    "baseline",
    "spelling_correction",
    "abbreviation_expansion",
    "behoerdensprache_expansion",
    "spelling_variant_normalization",
    "compound_splitting",  # == vollständige Pipeline (Stufe 5)
]


class QueryPreprocessor:

    def __init__(self, steps: List[Tuple[str, Callable]]):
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
        angewendeten Schritte unter '_preprocessing_applied'.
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


def build_preprocessing_steps(corpus: dict) -> List[Tuple[str, Callable]]:
    """Instanziiert jede Preprocessing-Komponente genau einmal (teure
    Wörterbuch-/Vokabular-Aufbauten sollen nicht pro Stufe wiederholt
    werden) und gibt sie in der festen Pipeline-Reihenfolge zurück."""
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
    assert [name for name, _ in steps] == PP_STEP_ORDER
    return steps


def build_staged_query_sets(steps: List[Tuple[str, Callable]], queries: dict) -> Dict[int, dict]:
    """Baut für jede Stufe 0..len(steps) einen eigenen vorverarbeiteten
    Query-Satz. Stufe 0 läuft ebenfalls durch QueryPreprocessor([]), damit
    _original_text/_preprocessing_applied konsistent gesetzt sind, auch
    wenn nichts verändert wird.
    """
    staged = {}
    for stage in range(len(steps) + 1):
        preprocessor = QueryPreprocessor(steps[:stage])
        staged[stage] = preprocessor.preprocess_queries(queries)
    return staged


# =====================================================
# PER-QUERY NORMALISIERUNG
# =====================================================

def normalize_per_query(per_query, k, corpus=None, qrels=None, top_n=5):
    rename = metric_labels(k)
    normalized = {}

    for item in per_query:
        entry = {
            rename.get(key, key): value
            for key, value in item.items()
            if key not in {"query_id", "top_hits"}
        }

        if "query_text" in item:
            entry["query_text"] = item["query_text"]
        if "original_query_text" in item:
            entry["original_query_text"] = item["original_query_text"]

        if item.get("top_hits"):
            hits = []
            for hit in item["top_hits"][:top_n]:
                doc_id = hit["doc_id"]
                doc = corpus.get(doc_id, {}) if corpus else {}
                hits.append(
                    {
                        "rank": hit["rank"],
                        "doc_id": doc_id,
                        "score": hit["score"],
                        "title": doc.get("title", ""),
                        "relevant": bool(qrels and qrels.get(item["query_id"], {}).get(doc_id, 0) > 0),
                    }
                )
            entry["top_hits"] = hits

        normalized[item["query_id"]] = entry

    return normalized


# =====================================================
# PLOTTING
# =====================================================

def plot_metrics(df, save_path, metrics):
    """metrics: Liste der Spaltennamen, die als Balken geplottet werden
    sollen (k-abhängig, siehe metric_labels())."""

    os.makedirs(Path(save_path).parent, exist_ok=True)

    df_sorted = df.sort_values(metrics[-1], ascending=False)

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
    # --k akzeptiert jetzt mehrere Werte, z.B. --k 10 100. Für jede
    # Kombination werden alle angegebenen k-Werte ausgewertet und als
    # eigene Spaltengruppe (Precision@10, Precision@100, ...) in dieselbe
    # Zeile der grid_summary.csv geschrieben.
    parser.add_argument("--k", nargs="+", type=int, default=[10, 100])
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument(
        "--kg-max-query-terms",
        type=int,
        default=30,
        help="Begrenzt die Anzahl der pro Query aus dem Term-Graph extrahierten "
             "Terme (Top-K nach Similarity). Ohne diese Grenze kann die "
             "KG-Query-Repräsentation bei großem Vokabular mehrere tausend "
             "Terme umfassen, was KG-Reranking/Retrieval pro Query drastisch "
             "verlangsamt. 0 oder negativ = unbegrenzt (altes Verhalten).",
    )
    parser.add_argument(
        "--use-cached-xgb",
        action="store_true",
        help="Falls gesetzt und XGB_MODEL_PATH existiert, wird das bereits "
             "trainierte XGB-Modell geladen statt neu zu trainieren.",
    )

    args = parser.parse_args()

    dataset_path = Path(args.dataset)

    # candidate_k muss mindestens so groß sein wie der größte k-Wert,
    # sonst werden für Recall@100 etc. gar nicht genug Kandidaten gezogen.
    if args.candidate_k < max(args.k):
        print(
            f"WARNUNG: --candidate-k ({args.candidate_k}) < max(--k) "
            f"({max(args.k)}). Setze candidate_k auf {max(args.k)}."
        )
        args.candidate_k = max(args.k)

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

    # Dedupliziert Query-Embeddings über Dense- und KG-Pfad hinweg (siehe
    # QueryEmbeddingCache-Docstring): ohne diesen Cache encodiert eine
    # Kombination wie "rrf+kg" denselben Query-Text zweimal.
    query_cache = QueryEmbeddingCache(dense.model) if dense is not None else None
    if dense is not None:
        dense.query_cache = query_cache

    query_expander = None
    if not args.skip_qe:
        query_expander = QueryExpander(
            bm25=bm25,
            corpus=corpus,
            doc_ids=bm25.doc_ids
        )

    # Preprocessing: Komponenten einmalig bauen, dann gestaffelte
    # Query-Sets für alle Stufen 0..5 vorab berechnen (statt nur
    # an/aus). Jede Komponente wird dabei weiterhin nur einmal
    # instanziiert (teure Wörterbuch-/Vokabular-Aufbauten).
    pp_steps = None
    staged_queries = None
    if not args.skip_preprocessing:
        print("Initializing Query Preprocessing (Spell Correction, "
              "Abbreviation Expansion, Behörden-Normalisierung, "
              "Spelling Variants, Compound Splitting)...")
        pp_steps = build_preprocessing_steps(corpus)
        staged_queries = build_staged_query_sets(pp_steps, queries)

    print("Initializing Semantic Skill KG (cache:", SEMANTIC_KG_CACHE_DIR, ")...")
    # Teilt sich die bereits geladene bge-m3-Instanz mit dem DenseRetriever
    # (falls vorhanden), statt das (große) Embedding-Modell ein zweites Mal
    # zu laden.
    kg = SemanticSkillKG(
        corpus,
        cache_dir=str(SEMANTIC_KG_CACHE_DIR),
        model=dense.model if dense is not None else None,
        query_cache=query_cache,
        max_query_terms=args.kg_max_query_terms if args.kg_max_query_terms > 0 else None,
    )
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

    # pp_stage_opts: 0 = Baseline (keine Vorverarbeitung), 1..5 = jeweils
    # kumulativ um einen weiteren Schritt erweitert (siehe PP_STAGE_LABELS).
    # Bei --skip-preprocessing bzw. wenn keine Komponenten gebaut wurden,
    # bleibt nur Stufe 0 übrig (entspricht dem alten pp_opts=[False]).
    if args.skip_preprocessing or pp_steps is None:
        pp_stage_opts = [0]
    else:
        pp_stage_opts = list(range(len(pp_steps) + 1))

    qe_opts = [False] if (args.skip_qe or query_expander is None) else [False, True]
    kg_opts = [False] if (args.skip_kg or kg_reranker is None) else [False, True]
    ce_opts = [False] if (args.skip_ce or ce_reranker is None) else [False, True]

    combos = list(itertools.product(args.bases, pp_stage_opts, qe_opts, kg_opts, ce_opts))

    # KG-Query-Terme vorab batched berechnen statt pro Kombination einzeln:
    # dieselbe kg-Instanz wird über alle bases/ce/k-Werte hinweg wiederverwendet,
    # der Query-Text hängt aber nur von (pp_stage, qe) ab -- ohne diesen
    # Vorab-Schritt würde SemanticSkillKG.extract_query_terms() denselben Text
    # bis zu len(args.bases) * len(ce_opts) * len(args.k) Mal einzeln neu
    # encodieren (bei log_queries mit 21k Queries der Hauptgrund für die
    # extrem lange Laufzeit).
    if kg_reranker is not None and True in kg_opts:
        text_variants = set()
        for pp_stage in pp_stage_opts:
            active = queries if pp_stage == 0 else staged_queries[pp_stage]
            texts = [q["text"] for q in active.values()]
            text_variants.update(texts)
            if query_expander is not None and True in qe_opts:
                text_variants.update(query_expander.expand(t) for t in texts)
        print(f"Precomputing KG query terms for {len(text_variants)} distinct query texts...")
        kg.precompute_query_terms(text_variants)

    # Stufen-Übersicht einmal vorab ausgeben, damit vor dem eigentlichen
    # Lauf klar ist, welche Preprocessing-Schritte pro Stufe kumulativ
    # aktiv sind (Stufe n enthält immer Stufe 1..n-1 + den n-ten Schritt,
    # nicht nur den n-ten Schritt isoliert).
    if pp_stage_opts != [0]:
        print("Preprocessing-Stufen (kumulativ):")
        for stage in pp_stage_opts:
            active_steps = PP_STEP_ORDER[:stage]
            steps_str = " + ".join(active_steps) if active_steps else "(keine)"
            print(f"  Stufe {stage} [{PP_STAGE_LABELS[stage]}]: {steps_str}")
        print()

    print(f"\nRunning {len(combos)} combinations x {len(args.k)} k-Werte "
          f"({args.k}) = {len(combos) * len(args.k)} Evaluationsläufe...\n")

    RESULT_DIR = Path("results/components")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    per_query_by_tag = {}

    # =====================================================
    # EVAL LOOP
    # =====================================================

    for base, pp_stage, use_qe, use_kg, use_ce in combos:

        active_queries = queries if pp_stage == 0 else staged_queries[pp_stage]
        pp_stage_label = PP_STAGE_LABELS[pp_stage]

        pipeline = ComponentPipeline(
            scorer=make_scorer(base),
            corpus=corpus,
            query_expander=query_expander if use_qe else None,
            kg_reranker=kg_reranker if use_kg else None,
            ce_reranker=ce_reranker if use_ce else None,
            candidate_k=args.candidate_k,
            normalize_before_kg=args.normalize_scores,
        )

        tag = pipeline.name + (f"+pp_{pp_stage_label}" if pp_stage > 0 else "")

        # Log zeigt explizit die kumulative Schrittliste dieser Stufe, nicht
        # nur den zuletzt hinzugekommenen Schritt (pp_stage_label allein
        # suggeriert fälschlich, dass nur dieser eine Schritt aktiv wäre).
        active_steps = PP_STEP_ORDER[:pp_stage]
        pp_info = f", pp_steps={active_steps}" if active_steps else ""
        print(f"-> {tag}  [pp_stage={pp_stage}{pp_info}]")

        row = {
            "model": tag,
            "pp_stage": pp_stage,
            "pp_stage_label": pp_stage_label,
            # Einzelne Boolean-Spalten pro Preprocessing-Schritt, damit sich
            # die Grid-Ergebnisse direkt nach jedem Schritt filtern lassen,
            # unabhängig von der kumulativen Reihenfolge.
            **{
                f"pp_{step_name}": pp_stage >= (idx + 1)
                for idx, step_name in enumerate(PP_STEP_ORDER)
            },
            "qe": use_qe,
            "kg": use_kg,
            "ce": use_ce,
        }

        for k in args.k:
            metrics, per_query = evaluate_model(
                pipeline.search,
                active_queries,
                qrels_test,
                k=k,
                collect_rankings=True,
                ranking_top_n=5,
            )

            per_query_normalized = normalize_per_query(
                per_query,
                k,
                corpus=corpus,
                qrels=qrels_test,
                top_n=5,
            )

            # evaluate_model() liefert metrics bereits mit den fertigen,
            # k-abhängigen Spaltennamen (z.B. "Precision@10"), NICHT mit
            # den kurzen Keys ('precision'/'recall'/...) -- die kurzen
            # Keys gibt es nur in den per_query-Items (siehe
            # normalize_per_query()). Deshalb hier direkt übernehmen statt
            # über metric_labels() umzumappen; bei mehreren k-Werten pro
            # Lauf landen "Precision@10" und "Precision@100" so
            # nebeneinander in derselben Zeile, ohne sich zu überschreiben.
            row.update(metrics)

            per_query_by_tag[f"{tag}__k{k}"] = per_query_normalized

            safe = tag.replace("+", "_")
            with open(RESULT_DIR / f"{safe}__k{k}.json", "w") as f:
                json.dump(per_query_normalized, f, indent=2)

        rows.append(row)

    # =====================================================
    # SUMMARY
    # =====================================================

    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "grid_summary.csv", index=False)

    df["model"] = df["model"].astype(str)

    # Sortierung nach nDCG des größten angeforderten k-Werts (bisheriges
    # Verhalten bei einem einzelnen --k entspricht dem alten Default).
    sort_col = metric_labels(max(args.k))["ndcg"]

    print("\n=== RESULTS ===")
    print(df.sort_values(sort_col, ascending=False))


if __name__ == "__main__":
    main()