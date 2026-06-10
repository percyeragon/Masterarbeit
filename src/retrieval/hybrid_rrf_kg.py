from src.retrieval.hybrid_rrf import HybridRRF
from src.retrieval.kg_reranker import KGReranker


class HybridRRFKG:

    def __init__(self, bm25, dense, corpus):

        self.hybrid = HybridRRF(
            bm25,
            dense
        )

        self.kg = KGReranker(corpus)

    def search(self, query, k=10):

        bm25_res = self.hybrid.bm25.search(query, 50)
        dense_res = self.hybrid.dense.search(query, 50)

        scores = self.hybrid.fusion.fuse(
            bm25_res,
            dense_res
        )

        scores = self.kg.rerank(
            query,
            scores
        )

        ranked = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return [doc for doc, _ in ranked[:k]]