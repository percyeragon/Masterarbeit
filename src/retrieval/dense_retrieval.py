"""Dense retrieval using cosine similarity over embeddings."""

from typing import List, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from loguru import logger


class DenseRetrieval:
    """Dense retrieval engine using cosine similarity over embeddings."""
    
    def __init__(self):
        """Initialize dense retrieval."""
        self.ids = []
        self.embeddings = None
        logger.info("DenseRetrieval initialized")
    
    def build_index(self, ids: List[str], embeddings: np.ndarray) -> None:
        """Build index from IDs and embeddings."""
        self.ids = ids
        self.embeddings = embeddings
        logger.info(f"Built dense index with {len(ids)} documents")
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        """Search for top-k most similar documents."""
        if self.embeddings is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        query_embedding = query_embedding.reshape(1, -1)
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = [(self.ids[idx], float(similarities[idx])) for idx in top_indices]
        
        return results
