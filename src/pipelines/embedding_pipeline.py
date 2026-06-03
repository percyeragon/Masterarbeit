"""Embedding pipeline for semantic vector generation."""

import re
from typing import List, Tuple
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from loguru import logger

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional dependency fallback
    SentenceTransformer = None

from src.models import JobPosting, CandidateProfile


class EmbeddingPipeline:
    """Pipeline for generating embeddings from job postings and candidate profiles."""
    
    def __init__(self, model_name: str = "sentence-transformers/multilingual-e5-base"):
        """Initialize embedding pipeline."""
        logger.info(f"Loading embedding model: {model_name}")
        self.model_name = model_name
        self._fallback_vectorizer = None

        if SentenceTransformer is None:
            logger.warning("sentence-transformers is unavailable; using fallback hashing embeddings")
            self.model = None
            self._use_fallback_embeddings()
            return

        try:
            self.model = SentenceTransformer(model_name)
            dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded. Embedding dimension: {dim}")
        except Exception as exc:
            logger.warning(f"Failed to load embedding model '{model_name}': {exc}")
            logger.warning("Falling back to local hashing embeddings so the pipeline can run offline")
            self.model = None
            self._use_fallback_embeddings()

    def _use_fallback_embeddings(self) -> None:
        """Configure a deterministic local embedding backend."""
        self._fallback_vectorizer = HashingVectorizer(
            n_features=768,
            alternate_sign=False,
            norm="l2",
            lowercase=False,
        )
        logger.info("Fallback embedding dimension: 768")
    
    @staticmethod
    def preprocess_text(text: str) -> str:
        """Preprocess text: lowercase, normalize whitespace."""
        text = text.lower()
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for single text."""
        processed = self.preprocess_text(text)
        if self.model is not None:
            embedding = self.model.encode(processed, convert_to_numpy=True)
            return embedding

        embedding = self._fallback_vectorizer.transform([processed]).toarray()[0].astype(np.float32)
        return embedding
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for multiple texts."""
        processed = [self.preprocess_text(t) for t in texts]
        if self.model is not None:
            embeddings = self.model.encode(processed, batch_size=batch_size, convert_to_numpy=True)
            return embeddings

        embeddings = self._fallback_vectorizer.transform(processed).toarray().astype(np.float32)
        return embeddings
    
    def embed_job_posting(self, job: JobPosting) -> Tuple[str, np.ndarray]:
        """Generate embedding for job posting."""
        embedding = self.embed_text(job.get_full_text())
        return job.job_id, embedding
    
    def embed_candidate_profile(self, candidate: CandidateProfile) -> Tuple[str, np.ndarray]:
        """Generate embedding for candidate profile."""
        embedding = self.embed_text(candidate.get_full_text())
        return candidate.candidate_id, embedding
    
    def embed_job_postings(self, jobs: List[JobPosting]) -> Tuple[List[str], np.ndarray]:
        """Generate embeddings for multiple job postings."""
        job_ids = [j.job_id for j in jobs]
        texts = [j.get_full_text() for j in jobs]
        embeddings = self.embed_batch(texts)
        return job_ids, embeddings
    
    def embed_candidate_profiles(self, candidates: List[CandidateProfile]) -> Tuple[List[str], np.ndarray]:
        """Generate embeddings for multiple candidates."""
        candidate_ids = [c.candidate_id for c in candidates]
        texts = [c.get_full_text() for c in candidates]
        embeddings = self.embed_batch(texts)
        return candidate_ids, embeddings
    
    def get_embedding_dimension(self) -> int:
        """Get embedding vector dimension."""
        if self.model is not None:
            return self.model.get_sentence_embedding_dimension()

        return self._fallback_vectorizer.n_features
