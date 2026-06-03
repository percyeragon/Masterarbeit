"""BM25 retrieval model."""

from typing import Dict, List, Tuple
from rank_bm25 import BM25Okapi
from .base import RetrievalModel


class BM25Model(RetrievalModel):
    """BM25 (Okapi) retrieval model."""

    def __init__(self):
        super().__init__("BM25")
        self.bm25 = None
        self.doc_ids = []
        self.documents = {}

    def index(self, documents: Dict[str, str]):
        """Index documents using BM25."""
        self.documents = documents
        self.doc_ids = list(documents.keys())
        
        # Tokenize documents
        tokenized_docs = []
        for doc_id in self.doc_ids:
            doc_text = documents[doc_id]
            tokens = doc_text.lower().split()
            tokenized_docs.append(tokens)
        
        # Initialize BM25
        self.bm25 = BM25Okapi(tokenized_docs)

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Retrieve top-k documents using BM25."""
        if self.bm25 is None:
            raise RuntimeError("Model not indexed. Call index() first.")
        
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        
        # Get top-k
        scored_docs = list(zip(self.doc_ids, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        return scored_docs[:top_k]
