from sentence_transformers import SentenceTransformer
import numpy as np
from collections import defaultdict


class SemanticSkillKG:

    def __init__(self, corpus, model_name="all-MiniLM-L6-v2"):

        self.model = SentenceTransformer(model_name)

        self.skills_vocab = set()
        self.skill_embeddings = {}

        self.graph = defaultdict(set)

        self._build(corpus)

    def _build(self, corpus):

        for doc in corpus.values():
            skills = doc.get("skills_list", [])
            skills = [s.lower().strip() for s in skills]

            for s in skills:
                self.skills_vocab.add(s)

        # embed all skills once
        skills_list = list(self.skills_vocab)
        embeddings = self.model.encode(skills_list, normalize_embeddings=True)

        for skill, emb in zip(skills_list, embeddings):
            self.skill_embeddings[skill] = emb

        # build semantic edges
        for i, s1 in enumerate(skills_list):
            for j, s2 in enumerate(skills_list):
                if i >= j:
                    continue

                sim = np.dot(
                    self.skill_embeddings[s1],
                    self.skill_embeddings[s2]
                )

                if sim > 0.6:
                    self.graph[s1].add(s2)
                    self.graph[s2].add(s1)

    def extract_query_skills(self, query, threshold=0.55):

        q_emb = self.model.encode(query, normalize_embeddings=True)

        matched = []

        for skill, emb in self.skill_embeddings.items():

            sim = np.dot(q_emb, emb)

            if sim > threshold:
                matched.append(skill)

        return matched

    def similarity(self, query_skills, doc_skills):

        if not query_skills or not doc_skills:
            return 0.0

        score = 0

        doc_skills = [d.lower().strip() for d in doc_skills]

        for qs in query_skills:
            for ds in doc_skills:

                if qs == ds:
                    score += 2

                elif ds in self.graph.get(qs, set()):
                    score += 1

        return score / (len(query_skills) + len(doc_skills) + 1e-9)