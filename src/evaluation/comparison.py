"""Compare multiple retrieval models."""

import csv
from typing import Dict, List
from dataclasses import dataclass, asdict
from .evaluator import Evaluator, RetrievalMetrics
from .models.base import RetrievalModel


@dataclass
class ModelResults:
    """Results for a single model."""
    model_name: str
    query_id: str
    precision: float
    recall: float
    f1: float


class ModelComparison:
    """Compare multiple retrieval models."""

    def __init__(self, k: int = 10):
        """Initialize comparison with cut-off k."""
        self.k = k
        self.results: List[ModelResults] = []

    def compare_models(
        self,
        models: Dict[str, RetrievalModel],
        queries: Dict[str, str],
        relevant_docs: Dict[str, set]
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare models on all queries.
        
        Args:
            models: Dict of model_name -> RetrievalModel
            queries: Dict of query_id -> query_text
            relevant_docs: Dict of query_id -> set of relevant doc_ids
            
        Returns:
            Dict of model_name -> aggregated metrics
        """
        self.results = []
        model_scores = {name: [] for name in models.keys()}
        
        # Evaluate each model on each query
        for query_id, query_text in queries.items():
            relevant = relevant_docs[query_id]
            
            for model_name, model in models.items():
                # Retrieve documents
                retrieved = model.retrieve(query_text, top_k=self.k)
                retrieved_ids = [doc_id for doc_id, score in retrieved]
                
                # Evaluate
                metrics = Evaluator.evaluate(retrieved_ids, relevant, k=self.k)
                
                # Store results
                self.results.append(ModelResults(
                    model_name=model_name,
                    query_id=query_id,
                    precision=metrics.precision,
                    recall=metrics.recall,
                    f1=metrics.f1
                ))
                
                model_scores[model_name].append(metrics)
        
        # Aggregate metrics per model
        aggregated = {}
        for model_name, metrics_list in model_scores.items():
            if metrics_list:
                avg_precision = sum(m.precision for m in metrics_list) / len(metrics_list)
                avg_recall = sum(m.recall for m in metrics_list) / len(metrics_list)
                avg_f1 = sum(m.f1 for m in metrics_list) / len(metrics_list)
                
                aggregated[model_name] = {
                    "precision": avg_precision,
                    "recall": avg_recall,
                    "f1": avg_f1
                }
        
        return aggregated

    def save_results(self, output_path: str):
        """Save detailed results to CSV."""
        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['model_name', 'query_id', 'precision', 'recall', 'f1'])
            writer.writeheader()
            for result in self.results:
                writer.writerow(asdict(result))

    def print_summary(self, aggregated: Dict[str, Dict[str, float]]):
        """Print summary of results."""
        print(f"\n{'='*60}")
        print(f"{'Model':<20} {'Precision':<12} {'Recall':<12} {'F1':<12}")
        print(f"{'='*60}")
        
        for model_name in sorted(aggregated.keys()):
            metrics = aggregated[model_name]
            print(f"{model_name:<20} {metrics['precision']:<12.4f} {metrics['recall']:<12.4f} {metrics['f1']:<12.4f}")
        
        print(f"{'='*60}\n")
