from collections import Counter, defaultdict
import math
import re
import numpy as np


class QueryExpander:

    STOPWORDS = {
        "the", "and", "for", "with", "this", "that",
        "from", "are", "was", "were", "been", "being",
        "into", "your", "you", "can", "will", "not",
        "but", "they", "them",
        "der", "die", "das", "ein", "eine",
        "und", "oder", "mit", "für",
        "von", "im", "in", "am", "an",
        "als", "auf", "ist", "sind",
        "gesucht", "kenntnisse", "besitzt"
    }

    # Minimal Role-Skill Priors (extensible)
    ROLE_MAP = {
        "data analyst": {
            "excel", "sql", "power bi", "tableau", "looker"
        },
        "data engineer": {
            "spark", "hadoop", "airflow", "databricks",
            "snowflake", "aws", "azure", "sql"
        },
        "data scientist": {
            "python", "r", "pytorch", "tensorflow",
            "sklearn", "numpy", "pandas"
        },
        "machine learning engineer": {
            "python", "pytorch", "tensorflow",
            "docker", "kubernetes", "numpy", "sklearn"
        },
        "business analyst": {
            "excel", "power bi", "tableau", "sql", "cognos"
        },
        "software engineer": {
            "python", "java", "docker", "aws",
            "kubernetes", "sql", "git"
        }
    }

    def __init__(
        self,
        bm25,
        corpus,
        doc_ids,
        top_k_docs=8,
        top_k_terms=5,
        min_df=3
    ):
        self.bm25 = bm25
        self.corpus = corpus
        self.doc_ids = doc_ids

        self.top_k_docs = top_k_docs
        self.top_k_terms = top_k_terms
        self.min_df = min_df

        self.doc_freq = self._compute_doc_freq()
        self.num_docs = len(corpus)

    # --------------------------------------------------

    def _tokenize(self, text):
        return re.findall(
            r"\b[a-zA-Z0-9\+\#\.\-]{2,}\b",
            str(text).lower()
        )

    # --------------------------------------------------

    def _extract_skills(self, doc):

        # bevorzugt strukturierte Skills
        if "skills_list" in doc and doc["skills_list"]:

            skills = doc["skills_list"]

            if isinstance(skills, list):
                out = []
                for s in skills:
                    out.extend(self._tokenize(s))
                return out

        # fallback: kein Freitext mehr für Expansion
        return []

    # --------------------------------------------------

    def _compute_doc_freq(self):

        df = defaultdict(int)

        for doc_id in self.doc_ids:

            doc = self.corpus[doc_id]

            skills = set(self._extract_skills(doc))

            for s in skills:
                df[s] += 1

        return df

    # --------------------------------------------------

    def _idf(self, term):

        df = self.doc_freq.get(term, 0)

        return math.log((self.num_docs + 1) / (df + 1)) + 1

    # --------------------------------------------------

    def _infer_role(self, query):

        q = query.lower()

        for role in self.ROLE_MAP.keys():
            if role in q:
                return role

        return None

    # --------------------------------------------------

    def expand(self, query):

        query_terms = set(self._tokenize(query))

        role = self._infer_role(query)
        role_prior = self.ROLE_MAP.get(role, None)

        scores = np.array(self.bm25.get_scores(query))

        top_idx = np.argsort(scores)[-self.top_k_docs:][::-1]

        term_weights = defaultdict(float)

        max_score = np.max(scores) + 1e-6

        # --------------------------------------------------
        # SKILL COLLECTION
        # --------------------------------------------------

        for idx in top_idx:

            doc_id = self.doc_ids[idx]
            doc = self.corpus[doc_id]

            skills = self._extract_skills(doc)

            if not skills:
                continue

            counts = Counter(skills)

            doc_score = (
                math.log1p(scores[idx]) /
                math.log1p(max_score)
            )

            for term, tf in counts.items():

                # basic filters
                if term in query_terms:
                    continue

                if term in self.STOPWORDS:
                    continue

                # DF filter (VERY IMPORTANT)
                if self.doc_freq.get(term, 0) < self.min_df:
                    continue

                # role constraint (key improvement)
                if role_prior is not None:
                    if term not in role_prior:
                        continue

                tf_weight = 1 + math.log(tf)

                idf = self._idf(term)

                term_weights[term] += (
                    doc_score *
                    tf_weight *
                    idf
                )

        # --------------------------------------------------
        # RANKING
        # --------------------------------------------------

        ranked_terms = sorted(
            term_weights.items(),
            key=lambda x: x[1],
            reverse=True
        )

        expansion_terms = [
            t for t, _ in ranked_terms[:self.top_k_terms]
        ]

        expanded_query = query

        if expansion_terms:
            expanded_query += " " + " ".join(expansion_terms)

        # --------------------------------------------------
        # DEBUG OUTPUT (thesis useful)
        # --------------------------------------------------
        """
        print("\n--- QUERY EXPANSION ---")
        print("QUERY   :", query)
        print("ROLE    :", role)
        print("EXPAND  :", expanded_query)
        print("TERMS   :", expansion_terms)
        print("----------------------\n")
        """
        return expanded_query