# Recruiting Semantic Search

AI-basierte semantische Suche und intelligente Zuordnung von Stellenanzeigen und Bewerberprofilen.

## Übersicht

Diese Masterarbeit entwickelt einen **KI-basierten Ansatz** zur semantischen Suche und intelligenten Matching von:
- **Stellenanzeigen** mit detaillierten Anforderungen
- **Bewerberprofilen** mit Fähigkeiten und Erfahrungen

### Kernmerkmale

**Semantische Embeddings** - Gemeinsamer Vektorraum für Jobs und Kandidaten  
**Dense Retrieval** - Semantic similarity search mit Transformers  
**Sparse Retrieval** - BM25-basierte Keyword-Suche  
**Hybrid Retrieval** - Kombination beider Ansätze mit RRF-Fusion  
**Flexible Matching** - Bidirektionales Matching (Job→Kandidaten und Kandidat→Jobs)  

## Technologie-Stack

- **Embeddings**: Sentence-Transformers (multilingual-e5)
- **Dense Search**: Scikit-learn (Cosine Similarity)
- **Sparse Search**: Rank-BM25 (Okapi BM25)
- **Data Models**: Pydantic v2
- **Testing**: pytest

## Installation

```bash
pip install -e .
pip install -e ".[dev]"
```

## Quick Start

```python
from src.models import JobPosting, CandidateProfile
from src.services import MatchingService

# Daten vorbereiten
job = JobPosting(
    job_id="job_001",
    title="Senior Data Scientist",
    company="Tech Corp",
    description="Build ML models for production",
    requirements="5+ years Python, ML, Statistics",
    location="Berlin"
)

candidates = [
    CandidateProfile(
        candidate_id="cand_001",
        name="Alice Johnson",
        summary="Data Scientist with 7 years experience",
        experience="7 years ML at BigTech",
        skills="Python, TensorFlow, PyTorch, SQL",
        education="MSc Computer Science"
    ),
]

# Service initialisieren und Matching durchführen
service = MatchingService()
service.index_candidates(candidates)

# Top-5 Kandidaten für eine Stelle finden
top_matches = service.find_matching_candidates(job, top_k=5)
for rank, (candidate, score) in enumerate(top_matches, 1):
    print(f"{rank}. {candidate.name} (Score: {score:.4f})")
```

## Projektstruktur

```
src/
├── models/                 # Datenmodelle
│   ├── job_posting.py
│   └── candidate_profile.py
├── pipelines/             # Embedding-Pipeline
│   └── embedding_pipeline.py
├── retrieval/             # Retrieval-Engines
│   ├── dense_retrieval.py
│   ├── sparse_retrieval.py
│   └── hybrid_retrieval.py
└── services/              # Business Logic
    └── matching_service.py

tests/
└── test_integration.py    # Integration Tests
```

## Phase 1: Semantische Matching-Pipeline ✅

- [x] Datenmodelle (JobPosting, CandidateProfile)
- [x] Embedding-Pipeline mit Sentence-Transformers
- [x] Dense Retrieval (Cosine Similarity)
- [x] Sparse Retrieval (BM25)
- [x] Hybrid Retrieval (RRF-Fusion)
- [x] Matching Service
- [x] Integration Tests
- [x] Evaluation Metriken (Precision@K, Recall@K, MRR)

## Phase 2: Erweiterte Features (geplant)

- [ ] Retrieval-Augmented Generation (RAG)
- [ ] Explainability Framework

- [ ] Web API
- [ ] UI Dashboard

## Lizenz

MIT
