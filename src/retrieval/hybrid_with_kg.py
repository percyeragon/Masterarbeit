import numpy as np

from retrieval.cross_encoder_reranker import CrossEncoderReranker
from retrieval.semantic_skill_kg import SemanticSkillKG


class HybridWithKG:

    def __init__(self, bm25, dense, corpus):

        self.bm25 = bm25
        self.dense = dense
        self.corpus = corpus

        # KG (semantic)
        self.kg = SemanticSkillKG(corpus)

        # Cross-Encoder reranker
        self.reranker = CrossEncoderReranker()

        # KG weight (controlled, small!)
        self.kg_weight = 0.3

    # =====================================================
    # Reciprocal Rank Fusion (RRF)
    # =====================================================
    def rrf(self, results, k=60):

        scores = {}

        for rank, doc_id in enumerate(results):
            scores[doc_id] = 1 / (k + rank + 1)

        return scores

    # =====================================================
    # MAIN SEARCH PIPELINE
    # =====================================================
    def search(self, query, k=10):

        # -------------------------
        # BASE RETRIEVAL
        # -------------------------
        bm25_res = self.bm25.search(query, k=50)
        dense_res = self.dense.search(query, k=50)

        scores = {}

        bm25_scores = self.rrf(bm25_res)
        dense_scores = self.rrf(dense_res)

        # -------------------------
        # FUSE BASE SCORES
        # -------------------------
        for doc_id, score in bm25_scores.items():
            scores[doc_id] = scores.get(doc_id, 0) + score

        for doc_id, score in dense_scores.items():
            scores[doc_id] = scores.get(doc_id, 0) + score

        # =====================================================
        # KG RE-RANKING (controlled influence)
        # =====================================================

        query_skills = self.kg.extract_query_skills(query)

        # restrict KG to top candidates only (noise reduction)
        top_candidates = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:50]

        top_doc_ids = [d for d, _ in top_candidates]

        for doc_id in top_doc_ids:

            doc_skills = self.corpus[doc_id].get("skills_list", [])

            kg_score = self.kg.similarity(query_skills, doc_skills)

            # safety: prevent over-influence
            kg_score = min(kg_score, 0.25)

            scores[doc_id] += self.kg_weight * kg_score

        # =====================================================
        # FINAL CANDIDATE SET (before neural rerank)
        # =====================================================

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_for_rerank = [d for d, _ in ranked[:50]]

        # =====================================================
        # CROSS-ENCODER RE-RANKING (FINAL STEP)
        # =====================================================

        final_docs = self.reranker.rerank(
            query=query,
            corpus=self.corpus,
            doc_ids=top_for_rerank,
            top_k=k
        )

        return final_docs