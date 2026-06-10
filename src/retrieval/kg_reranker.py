from src.retrieval.semantic_skill_kg import SemanticSkillKG


class KGReranker:

    def __init__(self, corpus, weight=0.3):

        self.corpus = corpus
        self.weight = weight

        self.kg = SemanticSkillKG(corpus)

    def rerank(self, query, scores):

        query_skills = self.kg.extract_query_skills(query)

        top_candidates = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:50]

        for doc_id, _ in top_candidates:

            doc_skills = self.corpus[doc_id].get(
                "skills_list",
                []
            )

            kg_score = self.kg.similarity(
                query_skills,
                doc_skills
            )

            kg_score = min(kg_score, 0.25)

            scores[doc_id] += self.weight * kg_score

        return scores