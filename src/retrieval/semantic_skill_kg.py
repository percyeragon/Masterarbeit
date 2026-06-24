from sentence_transformers import SentenceTransformer
import numpy as np
from collections import defaultdict
import re


class SemanticSkillKG:

    def __init__(
        self,
        corpus,
        model_name="BAAI/bge-m3",
        sim_threshold_skill=0.62,
        sim_threshold_query=0.55,
        min_term_len=3
    ):
        self.model = SentenceTransformer(model_name)

        self.sim_threshold_skill = sim_threshold_skill
        self.sim_threshold_query = sim_threshold_query
        self.min_term_len = min_term_len

        # graph
        self.jobs = {}                  # job_id -> text
        self.job_terms = defaultdict(set)

        self.term_vocab = set()
        self.term_embeddings = {}

        self.term_graph = defaultdict(dict)
        self.job_embeddings = {}

        self._build(corpus)

    # -------------------------------------------------
    # 1. TERM EXTRACTION (NO LABELS AVAILABLE)
    # -------------------------------------------------
    def _extract_terms(self, text: str):
        """
        Lightweight candidate term extraction.
        Replaceable with KeyBERT / LLM / NER later.
        """
        text = text.lower()

        # keep multi-word light structure via n-grams (simple heuristic)
        tokens = re.findall(r"[a-zäöüß]+", text)

        stop = {
            "und", "oder", "für", "mit", "eine", "einer", "einem",
            "der", "die", "das", "im", "in", "am", "bei", "als",
            "ich", "suche", "stelle", "vollzeit", "teilzeit"
        }

        tokens = [t for t in tokens if t not in stop and len(t) >= self.min_term_len]

        # unigram + lightweight bigram reconstruction
        bigrams = [" ".join(tokens[i:i+2]) for i in range(len(tokens)-1)]

        return set(tokens + bigrams)

    # -------------------------------------------------
    # 2. BUILD GRAPH
    # -------------------------------------------------
    def _build(self, corpus):

        for doc_id, doc in corpus.items():

            text = doc.get("text", "")
            self.jobs[doc_id] = text

            terms = self._extract_terms(text)

            self.job_terms[doc_id].update(terms)
            self.term_vocab.update(terms)

        # -------------------------
        # TERM EMBEDDINGS
        # -------------------------
        terms = list(self.term_vocab)

        emb = self.model.encode(terms, normalize_embeddings=True)

        self.term_embeddings = {
            t: e for t, e in zip(terms, emb)
        }

        # -------------------------
        # TERM GRAPH (semantic similarity)
        # -------------------------
        for i, t1 in enumerate(terms):
            for j in range(i + 1, len(terms)):

                t2 = terms[j]

                sim = float(np.dot(
                    self.term_embeddings[t1],
                    self.term_embeddings[t2]
                ))

                if sim >= self.sim_threshold_skill:
                    self.term_graph[t1][t2] = sim
                    self.term_graph[t2][t1] = sim

        # -------------------------
        # JOB EMBEDDINGS
        # -------------------------
        job_ids = list(self.jobs.keys())
        job_texts = list(self.jobs.values())

        job_emb = self.model.encode(job_texts, normalize_embeddings=True)

        self.job_embeddings = {
            jid: e for jid, e in zip(job_ids, job_emb)
        }

    # -------------------------------------------------
    # 3. QUERY → TERMS
    # -------------------------------------------------
    def extract_query_terms(self, query: str):
        q_emb = self.model.encode(query, normalize_embeddings=True)

        scored = []

        for term, emb in self.term_embeddings.items():
            sim = float(np.dot(q_emb, emb))
            if sim >= self.sim_threshold_query:
                scored.append((term, sim))

        scored.sort(key=lambda x: x[1], reverse=True)

        return [t for t, _ in scored]

    # -------------------------------------------------
    # 4. JOB SCORING (GRAPH + EXACT + SEMANTIC)
    # -------------------------------------------------
    def score_job(self, query_terms, job_id):

        job_terms = self.job_terms[job_id]

        score = 0.0

        for qt in query_terms:
            for jt in job_terms:

                # exact match boost
                if qt == jt:
                    score += 2.0

                # semantic neighbor boost
                elif jt in self.term_graph.get(qt, {}):
                    score += self.term_graph[qt][jt]

        # normalize
        return score / (len(query_terms) + len(job_terms) + 1e-9)

    # -------------------------------------------------
    # 5. RETRIEVAL
    # -------------------------------------------------
    def retrieve(self, query, top_k=5):

        query_terms = self.extract_query_terms(query)

        results = []

        for job_id in self.jobs:

            # hybrid: KG score + dense similarity
            kg_score = self.score_job(query_terms, job_id)

            dense_score = float(np.dot(
                self.job_embeddings[job_id],
                self.model.encode(query, normalize_embeddings=True)
            ))

            final_score = 0.6 * kg_score + 0.4 * dense_score

            results.append((job_id, final_score))

        results.sort(key=lambda x: x[1], reverse=True)

        return results[:top_k]