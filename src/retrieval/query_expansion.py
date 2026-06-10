from collections import Counter, defaultdict
import math
import re


class QueryExpander:

    TECH_TERMS = {
        "python", "java", "scala", "sql",
        "azure", "aws", "gcp",
        "databricks", "spark", "hadoop",
        "airflow", "snowflake", "dbt",
        "docker", "kubernetes", "terraform",
        "linux", "git", "pandas",
        "numpy", "pyspark", "etl",
        "data", "engineering", "engineer",
        "machine", "learning", "ml",
        "analytics", "warehouse",
        "postgresql", "mysql", "mongodb",
        "kafka", "flink"
    }

    STOPWORDS = {
        "the", "and", "for", "with", "this", "that",
        "from", "are", "was", "were", "been", "being",
        "into", "your", "you", "can", "will", "not",
        "but", "they", "them",

        # deutsche Stellenanzeigen
        "der", "die", "das", "ein", "eine",
        "einen", "einem", "einer",
        "und", "oder", "mit", "für",
        "von", "im", "in", "am", "an",
        "als", "auf", "ist", "sind",
        "gesucht", "kenntnisse", "besitzt",
        "m/w/d", "wmd"
    }

    def __init__(
        self,
        bm25,
        corpus,
        doc_ids,
        top_k_docs=5,
        top_k_terms=5
    ):

        self.bm25 = bm25
        self.corpus = corpus
        self.doc_ids = doc_ids

        self.top_k_docs = top_k_docs
        self.top_k_terms = top_k_terms

        self.doc_freq = self._compute_doc_freq()
        self.num_docs = len(corpus)

    # --------------------------------------------------

    def _tokenize(self, text):

        return re.findall(
            r"\b[a-zA-Z0-9\+\#\.\-]{2,}\b",
            text.lower()
        )

    # --------------------------------------------------

    def _compute_doc_freq(self):

        df = defaultdict(int)

        for doc_id in self.doc_ids:

            text = self.corpus[doc_id]["text"]

            tokens = set(
                self._tokenize(text)
            )

            for token in tokens:
                df[token] += 1

        return df

    # --------------------------------------------------

    def _idf(self, term):

        df = self.doc_freq.get(term, 0)

        return math.log(
            (self.num_docs + 1) / (df + 1)
        ) + 1

    # --------------------------------------------------

    def expand(self, query):

        query_terms = set(
            self._tokenize(query)
        )

        scores = self.bm25.get_scores(query)

        top_idx = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:self.top_k_docs]

        term_weights = defaultdict(float)

        for idx in top_idx:

            doc_score = scores[idx]

            doc_id = self.doc_ids[idx]

            text = self.corpus[doc_id]["text"]

            tokens = self._tokenize(text)

            counts = Counter(tokens)

            for term, tf in counts.items():

                if term in self.STOPWORDS:
                    continue

                if term in query_terms:
                    continue

                # nur technische Begriffe zulassen
                if term not in self.TECH_TERMS:
                    continue

                idf = self._idf(term)

                term_weights[term] += (
                    doc_score * tf * idf
                )

        ranked_terms = sorted(
            term_weights.items(),
            key=lambda x: x[1],
            reverse=True
        )

        expansion_terms = [
            term
            for term, _ in ranked_terms[:self.top_k_terms]
        ]

        if not expansion_terms:
            return query

        expanded_query = (
            query
            + " "
            + " ".join(expansion_terms)
        )

        return expanded_query