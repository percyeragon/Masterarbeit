"""Evaluation metrics for retrieval models."""

from typing import List, Set, Tuple
from dataclasses import dataclass


@dataclass
class RetrievalMetrics:
    """Container for retrieval evaluation metrics."""
    precision: float
    recall: float
    f1: float
    
    def __str__(self):
        return f"Precision: {self.precision:.4f}, Recall: {self.recall:.4f}, F1: {self.f1:.4f}"


class Evaluator:
    """Evaluate retrieval model performance."""

    @staticmethod
    def precision_at_k(retrieved: List[str], relevant: Set[str], k: int = 10) -> float:
        """
        Precision@k: Fraction of retrieved documents that are relevant.
        
        precision@k = |retrieved ∩ relevant| / min(k, |retrieved|)
        """
        if not retrieved or k == 0:
            return 0.0
        
        retrieved_at_k = set(retrieved[:k])
        hits = len(retrieved_at_k & relevant)
        return hits / len(retrieved_at_k)

    @staticmethod
    def recall_at_k(retrieved: List[str], relevant: Set[str], k: int = 10) -> float:
        """
        Recall@k: Fraction of relevant documents that are retrieved.
        
        recall@k = |retrieved ∩ relevant| / |relevant|
        """
        if not relevant:
            return 0.0
        
        retrieved_at_k = set(retrieved[:k])
        hits = len(retrieved_at_k & relevant)
        return hits / len(relevant)

    @staticmethod
    def f1_at_k(retrieved: List[str], relevant: Set[str], k: int = 10) -> float:
        """
        F1@k: Harmonic mean of precision and recall.
        
        F1@k = 2 * (precision@k * recall@k) / (precision@k + recall@k)
        """
        precision = Evaluator.precision_at_k(retrieved, relevant, k)
        recall = Evaluator.recall_at_k(retrieved, relevant, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)

    @staticmethod
    def evaluate(retrieved: List[str], relevant: Set[str], k: int = 10) -> RetrievalMetrics:
        """
        Evaluate retrieval results.
        
        Args:
            retrieved: List of retrieved document IDs (ordered by relevance)
            relevant: Set of relevant document IDs
            k: Cut-off for metrics
            
        Returns:
            RetrievalMetrics object with precision, recall, F1 at k
        """
        precision = Evaluator.precision_at_k(retrieved, relevant, k)
        recall = Evaluator.recall_at_k(retrieved, relevant, k)
        f1 = Evaluator.f1_at_k(retrieved, relevant, k)
        
        return RetrievalMetrics(precision=precision, recall=recall, f1=f1)


if __name__ == "__main__":
    # Test evaluation metrics
    retrieved = ["doc_001", "doc_002", "doc_003", "doc_004", "doc_005"]
    relevant = {"doc_001", "doc_003", "doc_005", "doc_010"}
    
    metrics = Evaluator.evaluate(retrieved, relevant, k=5)
    print(f"Retrieved: {retrieved}")
    print(f"Relevant: {relevant}")
    print(f"Metrics@5: {metrics}")
