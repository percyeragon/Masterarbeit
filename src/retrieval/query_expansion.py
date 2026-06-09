from collections import Counter, defaultdict
import math
import re


class QueryExpander:

    def __init__(self, bm25, corpus, doc_ids,
                 top_k_docs=5,
                 top_k_terms=15,
                 alpha=0.7):

        self.bm25 = bm25
        self.corpus = corpus
        self.doc_ids = doc_ids

        self.top_k_docs = top_k_docs
        self.top_k_terms = top_k_terms

        # weighting: original query vs expansion
        self.alpha = alpha

        # simple stopword set (can be replaced with spaCy later)
        self.stopwords = set([
            "the", "and", "for", "with", "this", "that", "from",
            "are", "was", "were", "been", "being", "into", "your",
            "you", "can", "will", "not", "but", "they", "them"
        ])

        # precompute document frequencies (IDF approximation)
        self.doc_freq = self._compute_doc_freq()
        self.num_docs = len(corpus)

    # -----------------------------------------------------

    def _compute_doc_freq(self):
        df = defaultdict(int)

        for doc_id in self.doc_ids:
            text = self.corpus[doc_id]["text"]
            tokens = set(self._tokenize(text))
            for t in tokens:
                df[t] += 1

        return df

    # -----------------------------------------------------

    def _tokenize(self, text):
        # slightly better than split()
        return re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())

    # -----------------------------------------------------

    def _idf(self, term):
        # smoothed IDF
        df = self.doc_freq.get(term, 0)
        return math.log((self.num_docs + 1) / (df + 1)) + 1

    # -----------------------------------------------------

    def expand(self, query):

        # 1. retrieve pseudo relevant docs
        scores = self.bm25.get_scores(query)

        top_idx = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:self.top_k_docs]

        # 2. collect weighted term counts
        term_weights = defaultdict(float)

        for idx in top_idx:

            doc_id = self.doc_ids[idx]
            text = self.corpus[doc_id]["text"]

            tokens = self._tokenize(text)

            for t in tokens:

                if t in self.stopwords:
                    continue

                tf = tokens.count(t)
                idf = self._idf(t)

                term_weights[t] += tf * idf

        # 3. sort terms by importance
        ranked_terms = sorted(
            term_weights.items(),
            key=lambda x: x[1],
            reverse=True
        )

        # 4. select top expansion terms
        expansion_terms = [
            term for term, _ in ranked_terms[:self.top_k_terms]
        ]

        # 5. controlled expansion (important!)
        expanded_query = query + " " + " ".join(expansion_terms)

        return expanded_query