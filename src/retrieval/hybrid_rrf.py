from src.retrieval.rrf_fusion import RRFFusion


class HybridRRF:

    def __init__(self, bm25, dense):

        self.bm25 = bm25
        self.dense = dense

        self.fusion = RRFFusion()

    def search(self, query, k=10):

        bm25_res = self.bm25.search(query, 50)
        dense_res = self.dense.search(query, 50)

        scores = self.fusion.fuse(
            bm25_res,
            dense_res
        )

        ranked = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return [doc for doc, _ in ranked[:k]]