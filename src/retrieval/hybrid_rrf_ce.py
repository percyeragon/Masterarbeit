from src.retrieval.hybrid_rrf import HybridRRF
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker


class HybridRRFCE:

    def __init__(self, bm25, dense, corpus):

        self.hybrid = HybridRRF(
            bm25,
            dense
        )

        self.corpus = corpus

        self.reranker = CrossEncoderReranker()

    def search(self, query, k=10):

        bm25_res = self.hybrid.bm25.search(query, 50)
        dense_res = self.hybrid.dense.search(query, 50)

        scores = self.hybrid.fusion.fuse(
            bm25_res,
            dense_res
        )

        ranked = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        candidates = [
            doc
            for doc, _ in ranked[:50]
        ]

        return self.reranker.rerank(
            query=query,
            corpus=self.corpus,
            doc_ids=candidates,
            top_k=k
        )