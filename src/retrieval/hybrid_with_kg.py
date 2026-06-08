import numpy as np
from retrieval.knowledge_graph import SkillKnowledgeGraph


class HybridWithKG:

    def __init__(self, bm25, dense, corpus, kg_weight=0.8):

        self.bm25 = bm25
        self.dense = dense
        self.corpus = corpus

        self.kg_weight = kg_weight

        self.kg = SkillKnowledgeGraph(corpus)

    # =====================================================
    # RRF (robust fusion baseline)
    # =====================================================
    def rrf(self, results, k=60):

        scores = {}

        for rank, doc_id in enumerate(results):
            scores[doc_id] = 1 / (k + rank + 1)

        return scores

    # =====================================================
    # MAIN SEARCH
    # =====================================================
    def search(self, query, k=10):

        # -------------------------
        # BASE RETRIEVALS
        # -------------------------
        bm25_res = self.bm25.search(query, k=50)
        dense_res = self.dense.search(query, k=50)

        scores = {}

        bm25_scores = self.rrf(bm25_res)
        dense_scores = self.rrf(dense_res)

        # -------------------------
        # FUSE BASE SIGNALS
        # -------------------------
        for doc_id, score in bm25_scores.items():
            scores[doc_id] = scores.get(doc_id, 0) + score

        for doc_id, score in dense_scores.items():
            scores[doc_id] = scores.get(doc_id, 0) + score

        # =====================================================
        # KG BOOST (FIXED + NOW MEANINGFUL)
        # =====================================================

        query_skills = self.kg.extract_query_skills(query)

        # DEBUG (optional, can remove later)
        # print("QUERY SKILLS:", query_skills)

        for doc_id in scores.keys():

            doc = self.corpus[doc_id]
            doc_skills = doc.get("skills_list", [])

            kg_score = self.kg.similarity(query_skills, doc_skills)

            kg_score = min(kg_score, 0.2)  # CAP
            scores[doc_id] += self.kg_weight * kg_score

            # only apply if meaningful signal exists
            if kg_score > 0:

                scores[doc_id] += self.kg_weight * kg_score

        # -------------------------
        # FINAL RANKING
        # -------------------------
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        return [doc_id for doc_id, _ in ranked[:k]]