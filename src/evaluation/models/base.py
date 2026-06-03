"""Base class for retrieval models."""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple


class RetrievalModel(ABC):
    """Abstract base class for retrieval models."""

    def __init__(self, name: str):
        """Initialize model with name."""
        self.name = name

    @abstractmethod
    def index(self, documents: Dict[str, str]):
        """Index documents for retrieval."""
        pass

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Retrieve top-k documents for a query.
        
        Args:
            query: Query string
            top_k: Number of top results to return
            
        Returns:
            List of (doc_id, score) tuples, ordered by score descending
        """
        pass
