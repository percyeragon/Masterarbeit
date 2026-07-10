"""
REST Service für die Interamt-Retrieval-Pipeline.

Startet einen FastAPI-Server, der die bestehende ComponentPipeline
(BM25 / Dense / RRF / Alpha / XGB + optional QE / KG / CE) über einen
/search Endpoint verfügbar macht.

Zusätzlich unterstützt der Endpoint ein Filter-Objekt, das VOR dem
eigentlichen Retrieval angewendet wird (Pre-Filter): die Kandidatenmenge
wird anhand von PLZ/Ort + Radius, Dienstverhältnis, Bereich,
Beschäftigungsdauer, Dienstort und Teilzeit/Vollzeit eingeschränkt,
bevor BM25/Dense/etc. überhaupt scoren.

NEU: /admin/reload Endpoint, um den Korpus (und alle davon abgeleiteten
Komponenten) zur Laufzeit zu aktualisieren, ohne den Prozess neu zu
starten. Die neue Pipeline wird komplett in einem separaten Objekt
aufgebaut ("Double Buffering") und erst danach atomar eingehängt, damit
laufende /search-Requests währenddessen nie einen halb-aktualisierten
Zustand sehen. DenseRetriever nutzt dabei intern einen inkrementellen
Embedding-Cache (nur neue/geänderte Dokumente werden neu encodiert).

Start:
    uvicorn rest_service:app --reload --port 8000

Beispiel-Request:
    POST /search
    {
        "query": "Sachbearbeiter IT-Sicherheit",
        "top_k": 10,
        "base": "bm25",
        "use_qe": true,
        "use_kg": false,
        "use_ce": true,
        "filters": {
            "plz_oder_ort": "18055",
            "max_distance_km": 50,
            "beschaeftigungsart": "Vollzeit",
            "dienstverhaeltnis": ["Beamter", "Angestellter"]
        }
    }

Beispiel-Request (Reload nach Korpus-Update):
    POST /admin/reload
    -> liest corpus.jsonl neu ein, encodiert nur geänderte/neue Docs,
       baut BM25/FAISS/KG/CE/Alpha/XGB neu auf und tauscht den globalen
       State atomar aus.

NEU: /evaluate und /evaluate/grid Endpoints. Beide nutzen die bereits
beim Startup/Reload initialisierten Komponenten (BM25/Dense/KG/CE/QE)
wieder -- es wird NICHTS davon neu aufgebaut, nur evaluate_model() auf
Basis von queries.jsonl + qrels/test.tsv (aus demselben DATASET_DIR)
ausgeführt. Das entspricht fachlich run_pipeline_grid.py, nur eben ohne
den teuren Re-Init aller Retriever bei jedem Aufruf.

Beispiel-Request (einzelne Kombination):
    POST /evaluate
    {
        "base": "rrf",
        "use_qe": true,
        "use_kg": false,
        "use_ce": true,
        "k": 10,
        "candidate_k": 50
    }

Beispiel-Request (mehrere Kombinationen, wie im Grid-Skript):
    POST /evaluate/grid
    {
        "bases": ["bm25", "rrf", "alpha"],
        "k": 10
    }
"""

import itertools
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pgeocode
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.retrieval.bm25_retrieval import BM25Retriever
from src.retrieval.dense_retrieval import DenseRetriever
from src.retrieval.hybrid_fusion import HybridFusionRetriever
from src.retrieval.kg_reranker import KGReranker
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker
from src.retrieval.query_expansion import QueryExpander
from src.retrieval.semantic_skill_kg import SemanticSkillKG
from src.retrieval.xgb_fusion_retriever import XGBFusionRetriever
from src.retrieval.spell_correction import SpellCorrector
from src.retrieval.abbreviation_expansion import AbbreviationExpander
from src.retrieval.spelling_variants import SpellingVariantNormalizer
from src.retrieval.behoerden_normalizer import BehoerdenNormalizer

from src.retrieval.pipeline import (
    BM25Scorer,
    DenseScorer,
    RRFScorer,
    AlphaFusionScorer,
    XGBScorer,
    ComponentPipeline,
)
from src.rerank.xgb_fusion import XGBFusionModel
from src.evaluation.evaluators import evaluate_model

logger = logging.getLogger("rest_service")
logging.basicConfig(level=logging.INFO)


# =====================================================
# KONFIGURATION
# =====================================================

DATASET_DIR = Path("data/processed/jobs_interamt_expert")
CORPUS_PATH = DATASET_DIR / "corpus.jsonl"
QUERIES_PATH = DATASET_DIR / "queries.jsonl"
QRELS_PATH = DATASET_DIR / "qrels" / "test.tsv"
XGB_MODEL_PATH = Path("models/xgb_fusion.json")
DENSE_CACHE_PATH = Path("models/dense_embeddings.npy")
SEMANTIC_KG_CACHE_DIR = Path("models/semantic_skill_cache")
ABBREVIATION_CONFIG_PATH = Path("config/abbreviations.json")
VARIANT_CONFIG_PATH = Path("config/spelling_variants.json")
BEHOERDEN_CONFIG_PATH = Path("config/behoerdensprache.json")

# ACHTUNG: Diese Feldnamen müssen zu deinem echten corpus.jsonl-Schema
# passen. Falls die Felder dort anders heißen oder noch nicht existieren,
# hier (und in SearchFilters weiter unten) anpassen.
FIELD_DIENSTVERHAELTNIS = "dienstverhaeltnis"
FIELD_BEREICH = "bereich"
FIELD_BESCHAEFTIGUNGSDAUER = "beschaeftigungsdauer"
FIELD_BESCHAEFTIGUNGSART = "beschaeftigungsart"  # erwarteter Wert: "Teilzeit" / "Vollzeit"
FIELD_DIENSTORT = "dienstort"  # angenommen: einzelner String. Falls Liste -> _any_in greift trotzdem.


# =====================================================
# DATEN-MODELLE (Request / Response)
# =====================================================

class SearchFilters(BaseModel):
    plz_oder_ort: Optional[str] = Field(
        default=None, description="Referenzpunkt für die Entfernungsberechnung, z.B. '18055' oder 'Rostock'"
    )
    max_distance_km: Optional[float] = Field(
        default=None, description="Maximale Luftlinien-Entfernung in km (nur wirksam zusammen mit plz_oder_ort)"
    )
    dienstverhaeltnis: Optional[List[str]] = None
    bereich: Optional[List[str]] = None
    beschaeftigungsdauer: Optional[List[str]] = None
    dienstort: Optional[List[str]] = None
    beschaeftigungsart: Optional[Literal["Teilzeit", "Vollzeit"]] = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 10
    candidate_k: int = 50
    filters: Optional[SearchFilters] = None
    base: Literal["bm25", "dense", "rrf", "alpha", "xgb"] = "bm25"
    use_qe: bool = False
    use_kg: bool = False
    use_ce: bool = False
    normalize_scores: bool = False
    alpha: float = 0.2
    correct_spelling: bool = Field(
        default=True, description="Rechtschreibfehler in der Query vor dem Retrieval automatisch korrigieren"
    )
    expand_abbreviations: bool = Field(
        default=True,
        description="Bekannte Abkürzungen (TVöD, m/w/d, SB, IT, ...) erkennen und ausgeschriebene Form ergänzen",
    )
    normalize_spelling_variants: bool = Field(
        default=True,
        description="Schreibvarianten (Gender-Formen, ß/ss, Homeoffice/Home-Office, ...) normalisieren",
    )
    normalize_behoerdensprache: bool = Field(
        default=True,
        description="Amtsdeutsch-Begriffe (Tätigkeitsmerkmale, Sachbearbeitung, ...) um Klartext-Synonyme ergänzen und umgekehrt",
    )


class SearchResultItem(BaseModel):
    doc_id: str
    title: Optional[str] = None
    score: float


class SearchResponse(BaseModel):
    query: str
    base: str
    num_candidates_after_filter: Optional[int] = None
    results: List[SearchResultItem]
    corrected_query: Optional[str] = None
    spelling_corrected: bool = False
    expanded_query: Optional[str] = None
    abbreviations_expanded: bool = False
    behoerdensprache_expanded_query: Optional[str] = None
    behoerdensprache_expanded: bool = False


class ReloadResponse(BaseModel):
    status: str
    num_documents: int
    duration_seconds: float


class EvaluateRequest(BaseModel):
    base: Literal["bm25", "dense", "rrf", "alpha", "xgb"] = "bm25"
    use_qe: bool = False
    use_kg: bool = False
    use_ce: bool = False
    k: int = 10
    candidate_k: int = 50
    normalize_scores: bool = False


class EvaluateResponse(BaseModel):
    model: str
    num_queries: int
    metrics: Dict[str, float]


class EvaluateGridRequest(BaseModel):
    bases: List[Literal["bm25", "dense", "rrf", "alpha", "xgb"]] = Field(
        default_factory=lambda: ["bm25", "dense", "rrf", "alpha"]
    )
    skip_qe: bool = False
    skip_kg: bool = False
    skip_ce: bool = False
    k: int = 10
    candidate_k: int = 50
    normalize_scores: bool = False


class EvaluateGridResultItem(BaseModel):
    model: str
    metrics: Dict[str, float]


class EvaluateGridResponse(BaseModel):
    num_queries: int
    num_combinations: int
    results: List[EvaluateGridResultItem]


# =====================================================
# GEO-HILFSFUNKTIONEN (PLZ/Ort -> Koordinaten, Distanz)
# =====================================================

_nomi = pgeocode.Nominatim("de")


def resolve_to_latlon(value: str) -> Optional[tuple]:
    """Löst eine 5-stellige PLZ oder einen Ortsnamen zu (lat, lon) auf."""
    value = value.strip()
    if not value:
        return None

    if value.isdigit() and len(value) == 5:
        rec = _nomi.query_postal_code(value)
        if rec is None or np.isnan(rec.latitude):
            return None
        return float(rec.latitude), float(rec.longitude)

    df = _nomi._data
    match = df[df["place_name"].str.lower() == value.lower()]
    if match.empty:
        return None
    rec = match.iloc[0]
    if np.isnan(rec.latitude):
        return None
    return float(rec.latitude), float(rec.longitude)


def haversine_km(lat1: float, lon1: float, lat2_arr: np.ndarray, lon2_arr: np.ndarray) -> np.ndarray:
    """Vektorisierte Haversine-Distanz in km."""
    R = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2_arr), np.radians(lon2_arr)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


# =====================================================
# FILTER-LOGIK
# =====================================================

def _any_in(doc_value: Any, allowed_values: List[str]) -> bool:
    """Prüft ob doc_value (String oder Liste) mit einem der erlaubten Werte übereinstimmt."""
    if doc_value is None:
        return False
    if isinstance(doc_value, list):
        return any(v in allowed_values for v in doc_value)
    return doc_value in allowed_values


def get_allowed_doc_ids(
    corpus: dict,
    filters: Optional[SearchFilters],
    doc_lats: np.ndarray,
    doc_lons: np.ndarray,
    doc_ids_with_geo: List[str],
) -> Optional[set]:
    """
    Berechnet die Menge erlaubter doc_ids basierend auf den Filterkriterien.
    Rückgabe None bedeutet: kein Filter aktiv, kompletter Korpus erlaubt.
    """
    if filters is None:
        return None

    has_categorical = any(
        [
            filters.dienstverhaeltnis,
            filters.bereich,
            filters.beschaeftigungsdauer,
            filters.dienstort,
            filters.beschaeftigungsart,
        ]
    )
    has_geo = filters.plz_oder_ort and filters.max_distance_km is not None

    if not has_categorical and not has_geo:
        return None

    allowed = set(corpus.keys())

    if has_categorical:
        for doc_id, doc in corpus.items():
            if doc_id not in allowed:
                continue
            if filters.dienstverhaeltnis and not _any_in(doc.get(FIELD_DIENSTVERHAELTNIS), filters.dienstverhaeltnis):
                allowed.discard(doc_id)
                continue
            if filters.bereich and not _any_in(doc.get(FIELD_BEREICH), filters.bereich):
                allowed.discard(doc_id)
                continue
            if filters.beschaeftigungsdauer and not _any_in(
                doc.get(FIELD_BESCHAEFTIGUNGSDAUER), filters.beschaeftigungsdauer
            ):
                allowed.discard(doc_id)
                continue
            if filters.dienstort and not _any_in(doc.get(FIELD_DIENSTORT), filters.dienstort):
                allowed.discard(doc_id)
                continue
            if filters.beschaeftigungsart and doc.get(FIELD_BESCHAEFTIGUNGSART) != filters.beschaeftigungsart:
                allowed.discard(doc_id)
                continue

    if has_geo:
        ref = resolve_to_latlon(filters.plz_oder_ort)
        if ref is None:
            logger.warning("PLZ/Ort '%s' konnte nicht aufgelöst werden.", filters.plz_oder_ort)
            return set()  # konservativ: kein Treffer statt stillem Ignorieren

        ref_lat, ref_lon = ref
        dists = haversine_km(ref_lat, ref_lon, doc_lats, doc_lons)
        within_radius = {
            doc_ids_with_geo[i] for i, d in enumerate(dists) if d <= filters.max_distance_km
        }
        allowed &= within_radius

    return allowed


# =====================================================
# GLOBALER STATE (einmal beim Start geladen, teure Objekte)
# =====================================================

class PipelineComponents:
    corpus: dict = {}
    queries: dict = {}
    qrels: dict = {}
    bm25: Optional[BM25Retriever] = None
    dense: Optional[DenseRetriever] = None
    alpha_retriever: Optional[HybridFusionRetriever] = None
    xgb_retriever: Optional[XGBFusionRetriever] = None
    query_expander: Optional[QueryExpander] = None
    kg_reranker: Optional[KGReranker] = None
    ce_reranker: Optional[CrossEncoderReranker] = None
    spell_corrector: Optional[SpellCorrector] = None
    abbreviation_expander: Optional[AbbreviationExpander] = None
    variant_normalizer: Optional[SpellingVariantNormalizer] = None
    behoerden_normalizer: Optional[BehoerdenNormalizer] = None
    doc_lats: np.ndarray = np.array([])
    doc_lons: np.ndarray = np.array([])
    doc_ids_with_geo: List[str] = []


PC = PipelineComponents()

# Schützt build_pipeline_components() davor, dass zwei Reloads
# gleichzeitig laufen (z.B. wenn versehentlich zweimal getriggert wird).
_reload_lock = threading.Lock()


def load_jsonl(path: Path) -> dict:
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            data[item["_id"]] = item
    return data


def load_qrels(path: Path) -> dict:
    """Erwartet TSV mit Header-Zeile: query-id\tcorpus-id\tscore (BEIR-Format)."""
    qrels: dict = {}
    with open(path, "r", encoding="utf-8") as f:
        next(f)  # Header überspringen
        for line in f:
            qid, docid, score = line.strip().split("\t")
            qrels.setdefault(qid, {})[docid] = float(score)
    return qrels


def build_doc_geo_cache(corpus: dict):
    """Löst pro Dokument den Dienstort zu Koordinaten auf (einmalig, gecacht)."""
    place_cache: dict = {}
    lats, lons, ids = [], [], []

    for doc_id, doc in corpus.items():
        ort = doc.get(FIELD_DIENSTORT)
        if isinstance(ort, list):
            ort = ort[0] if ort else None
        if not ort:
            continue

        if ort not in place_cache:
            place_cache[ort] = resolve_to_latlon(ort)

        latlon = place_cache[ort]
        if latlon is not None:
            lats.append(latlon[0])
            lons.append(latlon[1])
            ids.append(doc_id)

    return np.array(lats), np.array(lons), ids


def build_pipeline_components() -> PipelineComponents:
    """
    Baut eine komplette, frische PipelineComponents-Instanz auf Basis
    der aktuellen corpus.jsonl auf. Wird sowohl beim Startup als auch
    beim /admin/reload verwendet.

    Läuft bewusst auf einem NEUEN Objekt (nicht auf dem globalen PC),
    damit der bisherige globale State während des kompletten Builds
    weiter Requests bedienen kann (Double-Buffering). Der Aufrufer
    tauscht das Ergebnis erst danach atomar in die globale Variable PC.
    """
    new_pc = PipelineComponents()

    logger.info("Lade Korpus aus %s ...", CORPUS_PATH)
    if not CORPUS_PATH.exists():
        raise RuntimeError(f"Korpus nicht gefunden unter {CORPUS_PATH}")
    new_pc.corpus = load_jsonl(CORPUS_PATH)

    logger.info("Initialisiere Rechtschreibkorrektur ...")
    new_pc.spell_corrector = SpellCorrector(new_pc.corpus)

    logger.info("Initialisiere Abkürzungserkennung ...")
    new_pc.abbreviation_expander = AbbreviationExpander(
    custom_path=ABBREVIATION_CONFIG_PATH if ABBREVIATION_CONFIG_PATH.exists() else None
    )

    logger.info("Initialisiere Behördensprache-Normalisierung ...")
    new_pc.behoerden_normalizer = BehoerdenNormalizer(
        custom_path=BEHOERDEN_CONFIG_PATH if BEHOERDEN_CONFIG_PATH.exists() else None
    )

    logger.info("Initialisiere Schreibweisen-Normalisierung ...")
    new_pc.variant_normalizer = SpellingVariantNormalizer(
        custom_path=VARIANT_CONFIG_PATH if VARIANT_CONFIG_PATH.exists() else None
    )

    # Queries/Qrels sind nur für die /evaluate-Endpoints relevant und
    # rein optional -- falls die Dateien (noch) nicht existieren, bleibt
    # der Live-Service trotzdem voll funktionsfähig, nur /evaluate liefert
    # dann einen 503.
    if QUERIES_PATH.exists() and QRELS_PATH.exists():
        logger.info("Lade Evaluations-Queries/Qrels aus %s ...", DATASET_DIR)
        new_pc.queries = load_jsonl(QUERIES_PATH)
        new_pc.qrels = load_qrels(QRELS_PATH)
    else:
        logger.warning(
            "queries.jsonl oder qrels/test.tsv nicht gefunden unter %s — "
            "/evaluate-Endpoints bleiben deaktiviert.",
            DATASET_DIR,
        )
        new_pc.queries = {}
        new_pc.qrels = {}

    logger.info("Initialisiere BM25 ...")
    new_pc.bm25 = BM25Retriever(new_pc.corpus)

    logger.info("Initialisiere Dense Retriever (inkrementeller Embedding-Cache) ...")
    # DenseRetriever muss intern per Content-Hash erkennen, welche Docs
    # neu/geändert/entfernt sind, und nur diese neu encodieren.
    new_pc.dense = DenseRetriever(new_pc.corpus, cache_path=DENSE_CACHE_PATH)

    logger.info("Initialisiere Query Expansion ...")
    new_pc.query_expander = QueryExpander(
        bm25=new_pc.bm25, corpus=new_pc.corpus, doc_ids=new_pc.bm25.doc_ids
    )

    logger.info("Initialisiere KG Reranker ...")
    kg = SemanticSkillKG(new_pc.corpus, cache_dir=str(SEMANTIC_KG_CACHE_DIR))
    new_pc.kg_reranker = KGReranker(new_pc.corpus, kg)

    logger.info("Initialisiere Cross-Encoder Reranker ...")
    new_pc.ce_reranker = CrossEncoderReranker()

    logger.info("Initialisiere Alpha-Fusion Retriever ...")
    new_pc.alpha_retriever = HybridFusionRetriever(
        bm25_retriever=new_pc.bm25, dense_retriever=new_pc.dense, alpha=0.2
    )

    # XGB-Retriever: nur aktivieren, wenn ein trainiertes Modell vorliegt
    # (Training passiert offline, z.B. via scripts/train_xgb_model.py).
    # Ein Korpus-Reload lädt bewusst NICHT automatisch ein neues Modell
    # neu, sondern nur die aktuell auf Disk liegende Datei -- falls das
    # XGB-Modell separat neu trainiert wurde, liegt es bereits unter
    # XGB_MODEL_PATH und wird hier mit aufgenommen.
    if XGB_MODEL_PATH.exists():
        logger.info("Lade trainiertes XGB-Modell aus %s ...", XGB_MODEL_PATH)
        trained_model = XGBFusionModel()
        trained_model.load(XGB_MODEL_PATH)
        new_pc.xgb_retriever = XGBFusionRetriever(
            bm25=new_pc.bm25, dense=new_pc.dense, model=trained_model, corpus=new_pc.corpus
        )
    else:
        logger.warning(
            "Kein trainiertes XGB-Modell unter %s gefunden — base='xgb' bleibt deaktiviert.",
            XGB_MODEL_PATH,
        )
        new_pc.xgb_retriever = None

    logger.info("Baue Geo-Cache für Distanzfilter ...")
    new_pc.doc_lats, new_pc.doc_lons, new_pc.doc_ids_with_geo = build_doc_geo_cache(new_pc.corpus)

    logger.info("Pipeline-Build abgeschlossen. %d Dokumente geladen.", len(new_pc.corpus))
    return new_pc


# =====================================================
# FASTAPI APP
# =====================================================

app = FastAPI(title="Interamt Retrieval REST Service", version="1.0.0")


@app.on_event("startup")
def startup_event():
    global PC
    PC = build_pipeline_components()


def make_scorer(base: str):
    if base == "bm25":
        return BM25Scorer(PC.bm25)
    if base == "dense":
        return DenseScorer(PC.dense)
    if base == "rrf":
        return RRFScorer(PC.bm25, PC.dense)
    if base == "alpha":
        return AlphaFusionScorer(PC.alpha_retriever)
    if base == "xgb":
        if PC.xgb_retriever is None:
            raise HTTPException(
                status_code=400,
                detail="XGB-Retriever ist nicht geladen. Bitte zunächst ein trainiertes Modell bereitstellen.",
            )
        return XGBScorer(PC.xgb_retriever)
    raise HTTPException(status_code=400, detail=f"Unbekannte base: {base}")


@app.get("/health")
def health():
    return {"status": "ok", "num_documents": len(PC.corpus)}


@app.post("/admin/reload", response_model=ReloadResponse)
def reload_pipeline():
    """
    Liest corpus.jsonl neu ein und baut die komplette Pipeline neu auf.
    DenseRetriever nutzt dabei intern seinen inkrementellen Cache, sodass
    nur neue/geänderte Dokumente tatsächlich neu encodiert werden.

    Läuft NICHT als Blocking-Operation innerhalb des globalen State: Die
    neue Pipeline wird komplett separat aufgebaut. Erst nach erfolgreichem
    Aufbau wird die globale Referenz PC atomar ausgetauscht, sodass
    laufende /search-Requests währenddessen unbeeinträchtigt weiterlaufen.

    Falls der Build fehlschlägt (z.B. defekte corpus.jsonl), bleibt der
    bisherige PC unverändert erhalten und ein 500er wird zurückgegeben.
    """
    if not _reload_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Ein Reload läuft bereits. Bitte warten, bis dieser abgeschlossen ist.",
        )

    start = time.monotonic()
    try:
        try:
            new_pc = build_pipeline_components()
        except Exception as e:
            logger.exception("Pipeline-Reload fehlgeschlagen, bisheriger Zustand bleibt aktiv.")
            raise HTTPException(status_code=500, detail=f"Reload fehlgeschlagen: {e}")

        global PC
        PC = new_pc  # atomarer Referenz-Swap (GIL-geschützt)

        duration = time.monotonic() - start
        logger.info("Reload abgeschlossen in %.1fs (%d Dokumente).", duration, len(PC.corpus))

        return ReloadResponse(
            status="reloaded",
            num_documents=len(PC.corpus),
            duration_seconds=round(duration, 2),
        )
    finally:
        _reload_lock.release()


def _require_eval_data():
    if not PC.queries or not PC.qrels:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Keine Evaluationsdaten geladen (erwartet unter "
                f"{QUERIES_PATH} und {QRELS_PATH}). /evaluate ist erst "
                f"nutzbar, wenn beide Dateien vorhanden sind und die "
                f"Pipeline (neu) geladen wurde."
            ),
        )


@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate(req: EvaluateRequest):
    """
    Führt eine einzelne Kombination (base + QE/KG/CE) gegen die im
    Service bereits geladenen Evaluations-Queries/Qrels aus.

    Wichtig: Es wird NICHTS neu aufgebaut -- BM25/Dense/KG/CE/QE sind
    dieselben Objekte, die auch /search bedienen. Das entspricht fachlich
    einer einzelnen Zeile aus run_pipeline_grid.py, nur eben ohne den
    kompletten Re-Init-Overhead bei jedem Aufruf.
    """
    if not PC.corpus:
        raise HTTPException(status_code=503, detail="Service noch nicht vollständig initialisiert.")
    _require_eval_data()

    pipeline = ComponentPipeline(
        scorer=make_scorer(req.base),
        corpus=PC.corpus,
        query_expander=PC.query_expander if req.use_qe else None,
        kg_reranker=PC.kg_reranker if req.use_kg else None,
        ce_reranker=PC.ce_reranker if req.use_ce else None,
        candidate_k=req.candidate_k,
        normalize_before_kg=req.normalize_scores,
    )

    metrics, _per_query = evaluate_model(
        pipeline.search, PC.queries, PC.qrels, k=req.k
    )

    return EvaluateResponse(
        model=pipeline.name,
        num_queries=len(PC.queries),
        metrics=metrics,
    )


@app.post("/evaluate/grid", response_model=EvaluateGridResponse)
def evaluate_grid(req: EvaluateGridRequest):
    """
    Führt mehrere Kombinationen nacheinander aus (analog zu
    run_pipeline_grid.py), wieder ausschließlich auf den bereits
    geladenen Komponenten. QE/KG/CE werden -- wo verfügbar -- sowohl
    mit als auch ohne getestet, außer die jeweilige skip_*-Flag ist
    gesetzt.

    Achtung: base='xgb' erfordert ein bereits über XGB_MODEL_PATH
    geladenes Modell (siehe /health bzw. Logs beim Start/Reload).
    Läuft synchron -- bei vielen Kombinationen und aktivem
    Cross-Encoder-Reranking kann das mehrere Minuten dauern.
    """
    if not PC.corpus:
        raise HTTPException(status_code=503, detail="Service noch nicht vollständig initialisiert.")
    _require_eval_data()

    qe_opts = [False] if (req.skip_qe or PC.query_expander is None) else [False, True]
    kg_opts = [False] if (req.skip_kg or PC.kg_reranker is None) else [False, True]
    ce_opts = [False] if (req.skip_ce or PC.ce_reranker is None) else [False, True]

    bases = req.bases
    if "xgb" in bases and PC.xgb_retriever is None:
        logger.warning("base='xgb' angefragt, aber kein XGB-Modell geladen — wird übersprungen.")
        bases = [b for b in bases if b != "xgb"]

    combos = list(itertools.product(bases, qe_opts, kg_opts, ce_opts))
    logger.info("Starte Evaluate-Grid mit %d Kombinationen ...", len(combos))

    results: List[EvaluateGridResultItem] = []

    for base, use_qe, use_kg, use_ce in combos:
        pipeline = ComponentPipeline(
            scorer=make_scorer(base),
            corpus=PC.corpus,
            query_expander=PC.query_expander if use_qe else None,
            kg_reranker=PC.kg_reranker if use_kg else None,
            ce_reranker=PC.ce_reranker if use_ce else None,
            candidate_k=req.candidate_k,
            normalize_before_kg=req.normalize_scores,
        )

        logger.info("-> %s", pipeline.name)
        metrics, _per_query = evaluate_model(
            pipeline.search, PC.queries, PC.qrels, k=req.k
        )
        results.append(EvaluateGridResultItem(model=pipeline.name, metrics=metrics))

    return EvaluateGridResponse(
        num_queries=len(PC.queries),
        num_combinations=len(results),
        results=results,
    )

@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if not PC.corpus:
        raise HTTPException(status_code=503, detail="Service noch nicht vollständig initialisiert.")

    # --- Rechtschreibkorrektur (vor Filterung und Retrieval) ---
    query_for_retrieval = req.query
    corrected_query: Optional[str] = None
    spelling_corrected = False
    if req.correct_spelling and PC.spell_corrector is not None:
        corrected_query, spelling_corrected = PC.spell_corrector.correct(req.query)
        if spelling_corrected:
            logger.info("Rechtschreibkorrektur: '%s' -> '%s'", req.query, corrected_query)
            query_for_retrieval = corrected_query

    # --- Abkürzungserkennung (nach Rechtschreibkorrektur, vor Retrieval) ---
    abbreviations_expanded = False
    expanded_query_str: Optional[str] = None
    if req.expand_abbreviations and PC.abbreviation_expander is not None:
        expanded, abbreviations_expanded = PC.abbreviation_expander.expand(query_for_retrieval)
        if abbreviations_expanded:
            logger.info("Abkürzungen erkannt: '%s' -> '%s'", query_for_retrieval, expanded)
            expanded_query_str = expanded
            query_for_retrieval = expanded

    # --- Schreibvarianten-Normalisierung (nach Abkürzungen, vor Retrieval) ---
    variants_normalized = False
    normalized_query_str: Optional[str] = None
    if req.normalize_spelling_variants and PC.variant_normalizer is not None:
        normalized, variants_normalized = PC.variant_normalizer.expand_query(query_for_retrieval)
        if variants_normalized:
            logger.info("Schreibvarianten normalisiert: '%s' -> '%s'", query_for_retrieval, normalized)
            normalized_query_str = normalized
            query_for_retrieval = normalized

    # --- Behördensprache/Amtsdeutsch-Synonyme (nach Abkürzungen, vor Schreibvarianten) ---
    behoerdensprache_expanded = False
    behoerden_expanded_query_str: Optional[str] = None
    if req.normalize_behoerdensprache and PC.behoerden_normalizer is not None:
        behoerden_expanded, behoerdensprache_expanded = PC.behoerden_normalizer.expand_query(query_for_retrieval)
        if behoerdensprache_expanded:
            logger.info("Behördensprache erweitert: '%s' -> '%s'", query_for_retrieval, behoerden_expanded)
            behoerden_expanded_query_str = behoerden_expanded
            query_for_retrieval = behoerden_expanded

    # --- Pre-Filter (PLZ/Ort, Dienstverhältnis, Bereich, ...) ---
    allowed_ids = get_allowed_doc_ids(
        PC.corpus, req.filters, PC.doc_lats, PC.doc_lons, PC.doc_ids_with_geo
    )

    if allowed_ids is not None and len(allowed_ids) == 0:
        # Filter hat alles herausgefiltert -> leeres Ergebnis, kein Fehler
        return SearchResponse(
            query=req.query,
            base=req.base,
            num_candidates_after_filter=0,
            results=[],
            corrected_query=corrected_query if spelling_corrected else None,
            spelling_corrected=spelling_corrected,
            expanded_query=expanded_query_str,
            abbreviations_expanded=abbreviations_expanded,
            behoerdensprache_expanded_query=behoerden_expanded_query_str,
            behoerdensprache_expanded=behoerdensprache_expanded,
        )

    # --- Pipeline zusammenbauen (BM25 / Dense / RRF / Alpha / XGB + Modifier) ---
    pipeline = ComponentPipeline(
        scorer=make_scorer(req.base),
        corpus=PC.corpus,
        query_expander=PC.query_expander if req.use_qe else None,
        kg_reranker=PC.kg_reranker if req.use_kg else None,
        ce_reranker=PC.ce_reranker if req.use_ce else None,
        candidate_k=req.candidate_k,
        normalize_before_kg=req.normalize_scores,
    )

    # Wichtig: hier wird die ggf. korrigierte Query verwendet, nicht req.query.
    raw_results = pipeline.search(
        query_for_retrieval, k=req.top_k, allowed_ids=allowed_ids, return_scores=True
    )

    results = [
        SearchResultItem(
            doc_id=doc_id,
            title=PC.corpus.get(doc_id, {}).get("title"),
            score=float(score),
        )
        for doc_id, score in raw_results
    ]

    return SearchResponse(
        query=req.query,
        base=req.base,
        num_candidates_after_filter=len(allowed_ids) if allowed_ids is not None else len(PC.corpus),
        results=results,
        corrected_query=corrected_query if spelling_corrected else None,
        spelling_corrected=spelling_corrected,
        expanded_query=expanded_query_str,
        abbreviations_expanded=abbreviations_expanded,
        behoerdensprache_expanded_query=behoerden_expanded_query_str,
        behoerdensprache_expanded=behoerdensprache_expanded,
    )