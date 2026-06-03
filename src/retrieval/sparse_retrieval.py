"""Sparse retrieval using BM25 keyword-based search."""

from typing import List, Tuple
from rank_bm25 import BM25Okapi
from loguru import logger


class SparseRetrieval:
    """Sparse retrieval engine using BM25 algorithm."""
    
    def __init__(self):
        """Initialize sparse retrieval."""
        self.ids = []
        self.bm25 = None
        logger.info("SparseRetrieval initialized")
    
    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Simple tokenization: lowercase and split."""
        return text.lower().split()
    
    def build_index(self, ids: List[str], texts: List[str]) -> None:
        """Build BM25 index from documents."""
        tokenized = [self.tokenize(text) for text in texts]
        self.ids = ids
        self.bm25 = BM25Okapi(tokenized)
        logger.info(f"Built sparse BM25 index with {len(ids)} documents")
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Search for top-k most relevant documents using BM25."""
        if self.bm25 is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        tokenized_query = self.tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = [(self.ids[idx], float(scores[idx])) for idx in top_indices]
        
        return results
