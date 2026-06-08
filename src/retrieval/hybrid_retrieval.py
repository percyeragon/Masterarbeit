import numpy as np

class HybridRetriever:

    def __init__(self, bm25_retriever, dense_retriever):

        self.bm25 = bm25_retriever
        self.dense = dense_retriever

    def rrf(self, results, k=60):

        scores = {}

        for rank, doc_id in enumerate(results):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)

        return scores

    def search(self, query, k=10):

        bm25_res = self.bm25.search(query, k=50)
        dense_res = self.dense.search(query, k=50)

        scores = {}

        bm25_scores = self.rrf(bm25_res)
        dense_scores = self.rrf(dense_res)

        # merge
        for d, s in bm25_scores.items():
            scores[d] = scores.get(d, 0) + s

        for d, s in dense_scores.items():
            scores[d] = scores.get(d, 0) + s

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        return [d for d, _ in ranked[:k]]