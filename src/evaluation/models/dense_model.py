"""Dense embedding retrieval model with dummy embeddings."""

import hashlib
from typing import Dict, List, Tuple
import numpy as np
from .base import RetrievalModel


class DenseModel(RetrievalModel):
    """Dense embedding retrieval model (using deterministic dummy embeddings)."""

    def __init__(self, dim: int = 128):
        super().__init__("Dense Embedding")
        self.dim = dim
        self.doc_embeddings = {}
        self.documents = {}

    def _text_to_embedding(self, text: str) -> np.ndarray:
        """Convert text to deterministic embedding using hash."""
        # Create seed from text hash
        text_hash = hashlib.md5(text.encode()).digest()
        seed = int.from_bytes(text_hash[:4], byteorder='little')
        
        # Generate deterministic embedding
        rng = np.random.RandomState(seed)
        embedding = rng.randn(self.dim).astype(np.float32)
        
        # Normalize
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        return embedding

    def index(self, documents: Dict[str, str]):
        """Index documents by computing embeddings."""
        self.documents = documents
        self.doc_embeddings = {}
        
        for doc_id, doc_text in documents.items():
            self.doc_embeddings[doc_id] = self._text_to_embedding(doc_text)

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Retrieve top-k documents using cosine similarity."""
        if not self.doc_embeddings:
            raise RuntimeError("Model not indexed. Call index() first.")
        
        query_embedding = self._text_to_embedding(query)
        
        # Compute cosine similarity
        scores = []
        for doc_id, doc_embedding in self.doc_embeddings.items():
            similarity = np.dot(query_embedding, doc_embedding)
            scores.append((doc_id, similarity))
        
        # Sort by score and return top-k
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
