"""Tests for retrieval models."""

import pytest
from src.evaluation.models.bm25_model import BM25Model
from src.evaluation.models.dense_model import DenseModel
from src.evaluation.models.baseline_model import BaselineModel


class TestRetrievalModels:
    """Test retrieval model implementations."""

    @pytest.fixture
    def sample_documents(self):
        """Create sample documents for testing."""
        return {
            "doc_1": "machine learning algorithms for classification",
            "doc_2": "deep learning neural networks",
            "doc_3": "data science and analytics",
            "doc_4": "natural language processing",
            "doc_5": "computer vision and image analysis"
        }

    def test_bm25_retrieval(self, sample_documents):
        """Test BM25 model retrieval."""
        model = BM25Model()
        model.index(sample_documents)
        
        results = model.retrieve("machine learning", top_k=3)
        
        assert len(results) <= 3
        assert all(isinstance(item, tuple) and len(item) == 2 for item in results)
        assert all(isinstance(score, float) for doc_id, score in results)
        assert results[0][0] in sample_documents

    def test_dense_retrieval(self, sample_documents):
        """Test dense embedding model retrieval."""
        model = DenseModel()
        model.index(sample_documents)
        
        results = model.retrieve("machine learning", top_k=3)
        
        assert len(results) <= 3
        assert all(isinstance(item, tuple) and len(item) == 2 for item in results)
        assert all(isinstance(score, float) for doc_id, score in results)

    def test_baseline_retrieval(self, sample_documents):
        """Test baseline model retrieval."""
        model = BaselineModel()
        model.index(sample_documents)
        
        results = model.retrieve("machine learning", top_k=3)
        
        assert len(results) <= 3
        assert all(isinstance(item, tuple) and len(item) == 2 for item in results)

    def test_retrieval_without_indexing(self, sample_documents):
        """Test that models raise error when not indexed."""
        model = BM25Model()
        
        with pytest.raises(RuntimeError):
            model.retrieve("test query")

    def test_top_k_limit(self, sample_documents):
        """Test that top_k parameter is respected."""
        model = BM25Model()
        model.index(sample_documents)
        
        for k in [1, 2, 5, 100]:
            results = model.retrieve("test", top_k=k)
            assert len(results) <= k
            assert len(results) <= len(sample_documents)

    def test_model_names(self, sample_documents):
        """Test that models have correct names."""
        models = [BM25Model(), DenseModel(), BaselineModel()]
        expected_names = ["BM25", "Dense Embedding", "Keyword Baseline"]
        
        for model, name in zip(models, expected_names):
            assert model.name == name
