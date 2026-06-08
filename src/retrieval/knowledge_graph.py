from collections import defaultdict
from difflib import SequenceMatcher


class SkillKnowledgeGraph:

    def __init__(self, corpus):

        self.graph = defaultdict(set)
        self.skills_vocab = set()

        self.build_graph(corpus)

    # =====================================================
    # BUILD GRAPH
    # =====================================================
    def build_graph(self, corpus):

        for doc in corpus.values():

            skills = doc.get("skills_list", [])
            skills = [s.lower().strip() for s in skills]

            for s in skills:
                self.skills_vocab.add(s)

            # co-occurrence edges
            for i in range(len(skills)):
                for j in range(i + 1, len(skills)):
                    a, b = skills[i], skills[j]

                    self.graph[a].add(b)
                    self.graph[b].add(a)

    # =====================================================
    # LEVEL 3: FUZZY QUERY → SKILL EXTRACTION
    # =====================================================
    def extract_query_skills(self, query: str, threshold: float = 0.75):

        q = query.lower().strip()

        matched_skills = []

        for skill in self.skills_vocab:

            # similarity between query and skill phrase
            ratio = SequenceMatcher(None, q, skill).ratio()

            # also substring match (important boost)
            if ratio >= threshold or skill in q or q in skill:

                matched_skills.append(skill)

        # deduplicate
        return list(set(matched_skills))

    # =====================================================
    # KG SIMILARITY (unchanged but stable)
    # =====================================================
    def similarity(self, query_skills, doc_skills):

        if not query_skills or not doc_skills:
            return 0.0

        doc_skills = [d.lower().strip() for d in doc_skills]

        score = 0

        for qs in query_skills:
            for ds in doc_skills:

                # exact match (strong)
                if ds == qs:
                    score += 2

                # graph neighbor match (weak semantic relation)
                elif ds in self.graph.get(qs, set()):
                    score += 1

        return score / (len(query_skills) + len(doc_skills) + 1e-9)