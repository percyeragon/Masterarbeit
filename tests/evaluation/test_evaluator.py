"""Tests for evaluation metrics."""

import pytest
from src.evaluation.evaluator import Evaluator, RetrievalMetrics


class TestEvaluator:
    """Test evaluation metrics calculation."""

    def test_precision_at_k_all_relevant(self):
        """Test precision with all relevant documents."""
        retrieved = ["doc_1", "doc_2", "doc_3"]
        relevant = {"doc_1", "doc_2", "doc_3"}
        
        precision = Evaluator.precision_at_k(retrieved, relevant, k=3)
        assert precision == 1.0

    def test_precision_at_k_no_relevant(self):
        """Test precision with no relevant documents."""
        retrieved = ["doc_1", "doc_2", "doc_3"]
        relevant = {"doc_4", "doc_5"}
        
        precision = Evaluator.precision_at_k(retrieved, relevant, k=3)
        assert precision == 0.0

    def test_precision_at_k_partial(self):
        """Test precision with partial overlap."""
        retrieved = ["doc_1", "doc_2", "doc_3", "doc_4", "doc_5"]
        relevant = {"doc_1", "doc_3", "doc_5"}
        
        precision = Evaluator.precision_at_k(retrieved, relevant, k=5)
        assert precision == 0.6  # 3/5

    def test_recall_at_k_all_relevant(self):
        """Test recall with all relevant documents in top-k."""
        retrieved = ["doc_1", "doc_2", "doc_3"]
        relevant = {"doc_1", "doc_2", "doc_3"}
        
        recall = Evaluator.recall_at_k(retrieved, relevant, k=3)
        assert recall == 1.0

    def test_recall_at_k_no_relevant(self):
        """Test recall with no relevant documents."""
        retrieved = ["doc_1", "doc_2"]
        relevant = {"doc_3", "doc_4"}
        
        recall = Evaluator.recall_at_k(retrieved, relevant, k=2)
        assert recall == 0.0

    def test_recall_at_k_partial(self):
        """Test recall with partial overlap."""
        retrieved = ["doc_1", "doc_2", "doc_3", "doc_4"]
        relevant = {"doc_1", "doc_2", "doc_5", "doc_6"}
        
        recall = Evaluator.recall_at_k(retrieved, relevant, k=4)
        assert recall == 0.5  # 2/4

    def test_f1_score(self):
        """Test F1 score calculation."""
        retrieved = ["doc_1", "doc_2", "doc_3", "doc_4"]
        relevant = {"doc_1", "doc_2", "doc_5"}
        
        precision = Evaluator.precision_at_k(retrieved, relevant, k=4)
        recall = Evaluator.recall_at_k(retrieved, relevant, k=4)
        f1 = Evaluator.f1_at_k(retrieved, relevant, k=4)
        
        expected_f1 = 2 * (precision * recall) / (precision + recall)
        assert f1 == expected_f1

    def test_evaluate_full_metrics(self):
        """Test full evaluation function."""
        retrieved = ["doc_1", "doc_2", "doc_3"]
        relevant = {"doc_1", "doc_3"}
        
        metrics = Evaluator.evaluate(retrieved, relevant, k=3)
        
        assert isinstance(metrics, RetrievalMetrics)
        assert metrics.precision == 2/3
        assert metrics.recall == 1.0
        assert metrics.f1 > 0

    def test_k_limit(self):
        """Test that metrics respect k limit."""
        retrieved = ["doc_1", "doc_2", "doc_3", "doc_4", "doc_5"]
        relevant = {"doc_4", "doc_5"}
        
        precision_k2 = Evaluator.precision_at_k(retrieved, relevant, k=2)
        precision_k5 = Evaluator.precision_at_k(retrieved, relevant, k=5)
        
        assert precision_k2 == 0.0
        assert precision_k5 == 0.4
