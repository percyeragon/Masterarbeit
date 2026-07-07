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
"""

import json
import logging
from pathlib import Path
from typing import Any, List, Literal, Optional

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

from src.retrieval.pipeline import (
    BM25Scorer,
    DenseScorer,
    RRFScorer,
    AlphaFusionScorer,
    XGBScorer,
    ComponentPipeline,
)
from src.rerank.xgb_fusion import XGBFusionModel

logger = logging.getLogger("rest_service")
logging.basicConfig(level=logging.INFO)


# =====================================================
# KONFIGURATION
# =====================================================

DATASET_DIR = Path("data/processed/jobs_interamt_expert")
CORPUS_PATH = DATASET_DIR / "corpus.jsonl"
XGB_MODEL_PATH = Path("models/xgb_fusion.json")
DENSE_CACHE_PATH = Path("models/dense_embeddings.npy")
SEMANTIC_KG_CACHE_DIR = Path("models/semantic_skill_cache")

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


class SearchResultItem(BaseModel):
    doc_id: str
    title: Optional[str] = None
    score: float


class SearchResponse(BaseModel):
    query: str
    base: str
    num_candidates_after_filter: Optional[int] = None
    results: List[SearchResultItem]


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
    bm25: Optional[BM25Retriever] = None
    dense: Optional[DenseRetriever] = None
    alpha_retriever: Optional[HybridFusionRetriever] = None
    xgb_retriever: Optional[XGBFusionRetriever] = None
    query_expander: Optional[QueryExpander] = None
    kg_reranker: Optional[KGReranker] = None
    ce_reranker: Optional[CrossEncoderReranker] = None
    doc_lats: np.ndarray = np.array([])
    doc_lons: np.ndarray = np.array([])
    doc_ids_with_geo: List[str] = []


PC = PipelineComponents()


def load_jsonl(path: Path) -> dict:
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            data[item["_id"]] = item
    return data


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


# =====================================================
# FASTAPI APP
# =====================================================

app = FastAPI(title="Interamt Retrieval REST Service", version="1.0.0")


@app.on_event("startup")
def startup_event():
    logger.info("Lade Korpus aus %s ...", CORPUS_PATH)
    if not CORPUS_PATH.exists():
        raise RuntimeError(f"Korpus nicht gefunden unter {CORPUS_PATH}")

    PC.corpus = load_jsonl(CORPUS_PATH)

    logger.info("Initialisiere BM25 ...")
    PC.bm25 = BM25Retriever(PC.corpus)

    logger.info("Initialisiere Dense Retriever ...")
    PC.dense = DenseRetriever(PC.corpus, cache_path=DENSE_CACHE_PATH)

    logger.info("Initialisiere Query Expansion ...")
    PC.query_expander = QueryExpander(bm25=PC.bm25, corpus=PC.corpus, doc_ids=PC.bm25.doc_ids)

    logger.info("Initialisiere KG Reranker ...")
    kg = SemanticSkillKG(PC.corpus, cache_dir=str(SEMANTIC_KG_CACHE_DIR))
    PC.kg_reranker = KGReranker(PC.corpus, kg)

    logger.info("Initialisiere Cross-Encoder Reranker ...")
    PC.ce_reranker = CrossEncoderReranker()

    logger.info("Initialisiere Alpha-Fusion Retriever ...")
    PC.alpha_retriever = HybridFusionRetriever(
        bm25_retriever=PC.bm25, dense_retriever=PC.dense, alpha=0.2
    )

    # XGB-Retriever: nur aktivieren, wenn ein trainiertes Modell vorliegt
    # (Training passiert offline, z.B. via scripts/train_xgb_model.py).
    if XGB_MODEL_PATH.exists():
        logger.info("Lade trainiertes XGB-Modell aus %s ...", XGB_MODEL_PATH)
        trained_model = XGBFusionModel()
        trained_model.load(XGB_MODEL_PATH)
        PC.xgb_retriever = XGBFusionRetriever(
            bm25=PC.bm25, dense=PC.dense, model=trained_model, corpus=PC.corpus
        )
    else:
        logger.warning(
            "Kein trainiertes XGB-Modell unter %s gefunden — base='xgb' bleibt deaktiviert.",
            XGB_MODEL_PATH,
        )
        PC.xgb_retriever = None

    logger.info("Baue Geo-Cache für Distanzfilter ...")
    PC.doc_lats, PC.doc_lons, PC.doc_ids_with_geo = build_doc_geo_cache(PC.corpus)

    logger.info("Startup abgeschlossen. %d Dokumente geladen.", len(PC.corpus))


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


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if not PC.corpus:
        raise HTTPException(status_code=503, detail="Service noch nicht vollständig initialisiert.")

    allowed_ids = get_allowed_doc_ids(
        PC.corpus, req.filters, PC.doc_lats, PC.doc_lons, PC.doc_ids_with_geo
    )

    if allowed_ids is not None and len(allowed_ids) == 0:
        # Filter hat alles herausgefiltert -> leeres Ergebnis, kein Fehler
        return SearchResponse(
            query=req.query, base=req.base, num_candidates_after_filter=0, results=[]
        )

    pipeline = ComponentPipeline(
        scorer=make_scorer(req.base),
        corpus=PC.corpus,
        query_expander=PC.query_expander if req.use_qe else None,
        kg_reranker=PC.kg_reranker if req.use_kg else None,
        ce_reranker=PC.ce_reranker if req.use_ce else None,
        candidate_k=req.candidate_k,
        normalize_before_kg=req.normalize_scores,
    )

    # Setzt voraus, dass ComponentPipeline.search() um die Parameter
    # allowed_ids und return_scores erweitert wurde (siehe pipeline.py).
    raw_results = pipeline.search(
        req.query, k=req.top_k, allowed_ids=allowed_ids, return_scores=True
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
    )