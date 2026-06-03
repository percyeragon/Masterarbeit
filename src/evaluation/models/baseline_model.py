"""Baseline keyword matching retrieval model."""

from typing import Dict, List, Tuple
from .base import RetrievalModel


class BaselineModel(RetrievalModel):
    """Simple baseline: keyword matching with term frequency."""

    def __init__(self):
        super().__init__("Keyword Baseline")
        self.documents = {}

    def index(self, documents: Dict[str, str]):
        """Store documents (no real indexing needed for baseline)."""
        self.documents = documents

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Retrieve by counting matching query keywords in documents."""
        if not self.documents:
            raise RuntimeError("Model not indexed. Call index() first.")
        
        query_terms = set(query.lower().split())
        scores = []
        
        for doc_id, doc_text in self.documents.items():
            doc_terms = doc_text.lower().split()
            # Count matching terms
            matches = sum(1 for term in doc_terms if term in query_terms)
            scores.append((doc_id, matches))
        
        # Sort and return top-k
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
