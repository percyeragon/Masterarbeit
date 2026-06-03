"""Hybrid retrieval combining dense and sparse approaches."""

from typing import List, Tuple, Dict
import numpy as np
from loguru import logger

from .dense_retrieval import DenseRetrieval
from .sparse_retrieval import SparseRetrieval


class HybridRetrieval:
    """Hybrid retrieval combining dense and sparse retrieval with RRF fusion."""
    
    def __init__(self, alpha: float = 0.5):
        """Initialize hybrid retrieval.
        
        Args:
            alpha: Weight for dense retrieval (1-alpha for sparse). Range: [0, 1]
        """
        self.alpha = alpha
        self.dense_retriever = DenseRetrieval()
        self.sparse_retriever = SparseRetrieval()
        logger.info(f"HybridRetrieval initialized with alpha={alpha}")
    
    def build_index(self, ids: List[str], embeddings: np.ndarray, texts: List[str]) -> None:
        """Build both dense and sparse indices."""
        self.dense_retriever.build_index(ids, embeddings)
        self.sparse_retriever.build_index(ids, texts)
        logger.info("Built hybrid index (dense + sparse)")
    
    @staticmethod
    def reciprocal_rank_fusion(rankings: List[List[Tuple[str, float]]], k: int = 60) -> Dict[str, float]:
        """Combine rankings using Reciprocal Rank Fusion (RRF)."""
        rrf_scores = {}
        for ranking in rankings:
            for rank, (doc_id, _) in enumerate(ranking, 1):
                score = 1 / (k + rank)
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + score
        return rrf_scores
    
    def search(self, query_embedding: np.ndarray, query_text: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Hybrid search combining dense and sparse results."""
        # Get results from both retrievers
        dense_results = self.dense_retriever.search(query_embedding, top_k=top_k * 2)
        sparse_results = self.sparse_retriever.search(query_text, top_k=top_k * 2)
        
        # Combine using RRF
        rrf_scores = self.reciprocal_rank_fusion([dense_results, sparse_results])
        
        # Return top-k
        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return sorted_results
