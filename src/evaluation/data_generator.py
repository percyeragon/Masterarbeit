"""Generate dummy dataset for evaluation."""

import random
from dataclasses import dataclass
from typing import Dict, List, Set


@dataclass
class Document:
    """A document in the corpus."""
    doc_id: str
    title: str
    content: str


@dataclass
class Query:
    """A query with ground truth relevant documents."""
    query_id: str
    text: str
    relevant_docs: Set[str]  # doc_ids that are relevant


class DataGenerator:
    """Generate dummy dataset for retrieval evaluation."""

    SAMPLE_TOPICS = [
        "machine learning", "deep learning", "neural networks", "data science",
        "python programming", "web development", "cloud computing", "databases",
        "artificial intelligence", "natural language processing", "computer vision",
        "reinforcement learning", "transfer learning", "transformer models",
        "BERT", "GPT", "embeddings", "recommendation systems", "time series",
        "computer graphics", "distributed systems"
    ]

    SAMPLE_ADJECTIVES = [
        "advanced", "scalable", "efficient", "robust", "novel",
        "fast", "accurate", "real-time", "optimized", "distributed",
        "parallel", "incremental", "approximate", "exact", "hybrid"
    ]

    def __init__(self, seed: int = 42):
        """Initialize with random seed."""
        random.seed(seed)

    def generate_documents(self, num_docs: int = 100) -> Dict[str, Document]:
        """Generate dummy documents."""
        documents = {}
        for i in range(num_docs):
            doc_id = f"doc_{i:04d}"
            topic = random.choice(self.SAMPLE_TOPICS)
            adj = random.choice(self.SAMPLE_ADJECTIVES)
            
            title = f"{adj.capitalize()} {topic.title()} Techniques"
            
            # Generate multi-sentence content
            content_sentences = [
                f"This document discusses {topic} in detail.",
                f"We present {adj} methods for {topic}.",
                f"Our approach improves {topic} performance.",
                f"The results show benefits for {topic} applications.",
                f"Future work in {topic} includes optimization."
            ]
            content = " ".join(content_sentences)
            
            documents[doc_id] = Document(doc_id=doc_id, title=title, content=content)
        
        return documents

    def generate_queries(
        self, 
        documents: Dict[str, Document], 
        num_queries: int = 20,
        rel_per_query: int = 5
    ) -> Dict[str, Query]:
        """Generate queries with ground truth relevant documents."""
        queries = {}
        doc_ids = list(documents.keys())
        
        for i in range(num_queries):
            query_id = f"query_{i:02d}"
            
            # Pick random topic for query
            topic = random.choice(self.SAMPLE_TOPICS)
            adj = random.choice(self.SAMPLE_ADJECTIVES)
            text = f"{adj} {topic}"
            
            # Randomly select relevant documents
            # Some docs will be relevant if they contain similar topics
            relevant_docs = set()
            for doc_id in doc_ids:
                doc = documents[doc_id]
                # Simple relevance: document is relevant if it shares the topic/adjective
                if (topic.lower() in doc.content.lower() or 
                    topic.lower() in doc.title.lower() or
                    adj.lower() in doc.content.lower() or
                    adj.lower() in doc.title.lower()):
                    relevant_docs.add(doc_id)
            
            # Ensure we have some relevant docs (if too few, randomly add some)
            if len(relevant_docs) < rel_per_query:
                additional = random.sample(
                    [d for d in doc_ids if d not in relevant_docs],
                    min(rel_per_query - len(relevant_docs), len(doc_ids) - len(relevant_docs))
                )
                relevant_docs.update(additional)
            
            # Limit to rel_per_query docs
            relevant_docs = set(random.sample(list(relevant_docs), 
                                             min(rel_per_query, len(relevant_docs))))
            
            queries[query_id] = Query(query_id=query_id, text=text, relevant_docs=relevant_docs)
        
        return queries

    def generate_dataset(self, num_docs: int = 100, num_queries: int = 20):
        """Generate complete dataset."""
        documents = self.generate_documents(num_docs)
        queries = self.generate_queries(documents, num_queries)
        return documents, queries


if __name__ == "__main__":
    gen = DataGenerator()
    docs, queries = gen.generate_dataset()
    
    print(f"Generated {len(docs)} documents and {len(queries)} queries")
    print(f"\nSample document:")
    print(f"  {list(docs.values())[0]}")
    print(f"\nSample query:")
    sample_query = list(queries.values())[0]
    print(f"  {sample_query.query_id}: '{sample_query.text}'")
    print(f"  Relevant docs: {sample_query.relevant_docs}")
