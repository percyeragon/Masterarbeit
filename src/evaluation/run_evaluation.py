"""Main script to run evaluation."""

from src.evaluation.data_generator import DataGenerator
from src.evaluation.models.bm25_model import BM25Model
from src.evaluation.models.dense_model import DenseModel
from src.evaluation.models.baseline_model import BaselineModel
from src.evaluation.comparison import ModelComparison
import os


def main():
    """Run complete evaluation pipeline."""
    
    print("🚀 Retrieval Model Evaluation Framework")
    print("=" * 60)
    
    # Generate dataset
    print("\n1️⃣  Generating dataset...")
    gen = DataGenerator(seed=42)
    documents, queries = gen.generate_dataset(num_docs=100, num_queries=20)
    print(f"   ✓ Generated {len(documents)} documents")
    print(f"   ✓ Generated {len(queries)} queries")
    
    # Prepare document texts (combining title + content)
    doc_texts = {
        doc_id: f"{doc.title}. {doc.content}"
        for doc_id, doc in documents.items()
    }
    
    # Prepare query data
    query_texts = {query_id: query.text for query_id, query in queries.items()}
    relevant_docs = {query_id: query.relevant_docs for query_id, query in queries.items()}
    
    # Initialize models
    print("\n2️⃣  Initializing models...")
    models = {
        "BM25": BM25Model(),
        "Dense Embedding": DenseModel(),
        "Keyword Baseline": BaselineModel()
    }
    
    # Index documents
    print("\n3️⃣  Indexing documents...")
    for model_name, model in models.items():
        model.index(doc_texts)
        print(f"   ✓ {model_name} indexed")
    
    # Run comparison
    print("\n4️⃣  Evaluating models...")
    comparison = ModelComparison(k=10)
    aggregated = comparison.compare_models(models, query_texts, relevant_docs)
    
    # Print summary
    print("\n5️⃣  Results Summary:")
    comparison.print_summary(aggregated)
    
    # Save detailed results
    output_dir = "evaluation_results"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "detailed_results.csv")
    comparison.save_results(output_path)
    print(f"   ✓ Detailed results saved to {output_path}")
    
    # Print sample queries and retrievals
    print("\n6️⃣  Sample Retrievals:")
    sample_queries = list(query_texts.items())[:3]
    
    for query_id, query_text in sample_queries:
        print(f"\n   Query: {query_id} - '{query_text}'")
        print(f"   Relevant docs: {len(relevant_docs[query_id])}")
        
        # Show BM25 results
        bm25_results = models["BM25"].retrieve(query_text, top_k=5)
        print(f"   Top-5 BM25: {[doc_id for doc_id, score in bm25_results]}")
        
        # Show Dense results
        dense_results = models["Dense Embedding"].retrieve(query_text, top_k=5)
        print(f"   Top-5 Dense: {[doc_id for doc_id, score in dense_results]}")


if __name__ == "__main__":
    main()
