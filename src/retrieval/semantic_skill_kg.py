import logging
from sentence_transformers import SentenceTransformer
import numpy as np
import os
import json
import pickle
from pathlib import Path
from typing import Optional
from collections import defaultdict
from tqdm.auto import tqdm
import re

try:
    import faiss
    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False

logger = logging.getLogger(__name__)


class SemanticSkillKG:

    def __init__(
        self,
        corpus,
        model_name="BAAI/bge-m3",
        sim_threshold_skill=0.62,
        sim_threshold_query=0.55,
        min_term_len=3,
        ann_backend="auto",       # "faiss", "exact", or "auto" (faiss if available & vocab large)
        ann_top_k=50,             # neighbors per term to retrieve from the ANN index
        ann_threshold_vocab=8000  # above this vocab size, "auto" switches to faiss if installed
        , cache_dir: Optional[str] = None, force_rebuild: bool = False
    ):
        self.model = SentenceTransformer(model_name)

        self.sim_threshold_skill = sim_threshold_skill
        self.sim_threshold_query = sim_threshold_query
        self.min_term_len = min_term_len

        self.ann_backend = ann_backend
        self.ann_top_k = ann_top_k
        self.ann_threshold_vocab = ann_threshold_vocab

        # graph
        self.jobs = {}                  # job_id -> text
        self.job_terms = defaultdict(set)

        self.term_vocab = []
        self.term_index = {}            # term -> row index in term matrix
        self.term_matrix = None         # (n_terms, dim)

        self.term_graph = defaultdict(dict)
        self.term_faiss_index = None    # kept around for reuse in query expansion if desired

        self.job_ids = []
        self.job_matrix = None          # (n_jobs, dim)

        # cache directory (optional)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

        # try to load from cache if available and not forcing rebuild
        loaded = False
        if self.cache_dir and not force_rebuild:
            try:
                loaded = self._try_load_cache(corpus)
                if not loaded:
                    logger.warning(
                        "KG-Cache unter %s nicht nutzbar (siehe vorherige Log-Zeile für Grund) — baue neu.",
                        self.cache_dir,
                    )
                else:
                    logger.info("KG-Cache erfolgreich geladen aus %s (%d Dokumente).", self.cache_dir, len(self.jobs))
            except Exception:
                logger.exception(
                    "Unerwarteter Fehler beim Laden des KG-Cache unter %s — baue neu.", self.cache_dir
                )
                loaded = False
        elif force_rebuild:
            logger.info("force_rebuild=True gesetzt — KG-Cache wird ignoriert und neu gebaut.")

        if not loaded:
            self._build(corpus)
            if self.cache_dir:
                try:
                    self._save_cache()
                    logger.info("KG-Cache gespeichert unter %s.", self.cache_dir)
                except Exception:
                    logger.exception("Fehler beim Speichern des KG-Cache unter %s.", self.cache_dir)

    def _try_load_cache(self, corpus) -> bool:
        """Attempt to load cached artifacts. Returns True if successful and compatible."""
        cd = self.cache_dir
        if not cd.exists() or not cd.is_dir():
            logger.info("KG-Cache-Verzeichnis %s existiert nicht — kein Cache vorhanden.", cd)
            return False

        # required files
        required = [
            cd / "jobs.json",
            cd / "job_terms.json",
            cd / "term_vocab.json",
            cd / "term_matrix.npy",
            cd / "term_index.json",
            cd / "term_graph.pkl",
            cd / "job_ids.json",
            cd / "job_matrix.npy",
        ]
        missing = [p.name for p in required if not p.exists()]
        if missing:
            logger.info("KG-Cache unvollständig unter %s, fehlende Dateien: %s", cd, missing)
            return False

        # load
        with open(cd / "jobs.json", "r", encoding="utf-8") as f:
            self.jobs = json.load(f)

        with open(cd / "job_terms.json", "r", encoding="utf-8") as f:
            jt = json.load(f)
            # convert lists back to sets
            self.job_terms = defaultdict(set, {k: set(v) for k, v in jt.items()})

        with open(cd / "term_vocab.json", "r", encoding="utf-8") as f:
            self.term_vocab = json.load(f)

        self.term_index = json.loads((cd / "term_index.json").read_text(encoding="utf-8"))

        self.term_matrix = np.load(cd / "term_matrix.npy").astype(np.float32)

        with open(cd / "term_graph.pkl", "rb") as f:
            self.term_graph = pickle.load(f)

        with open(cd / "job_ids.json", "r", encoding="utf-8") as f:
            self.job_ids = json.load(f)

        self.job_matrix = np.load(cd / "job_matrix.npy").astype(np.float32)

        # sanity: corpus keys must match cached jobs keys
        cached_keys = set(self.jobs.keys())
        current_keys = set(corpus.keys())
        if current_keys != cached_keys:
            diff = current_keys ^ cached_keys
            logger.info(
                "KG-Cache passt nicht zum aktuellen Korpus (Cache: %d Dokumente, aktuell: %d Dokumente, "
                "Differenz: %d IDs, z.B. %s) — verwerfe Cache.",
                len(cached_keys), len(current_keys), len(diff), list(diff)[:5],
            )
            return False

        return True

    def _save_cache(self):
        cd = self.cache_dir
        cd.mkdir(parents=True, exist_ok=True)

        with open(cd / "jobs.json", "w", encoding="utf-8") as f:
            json.dump(self.jobs, f, ensure_ascii=False)

        # convert sets to lists for json
        jt = {k: list(v) for k, v in self.job_terms.items()}
        with open(cd / "job_terms.json", "w", encoding="utf-8") as f:
            json.dump(jt, f, ensure_ascii=False)

        with open(cd / "term_vocab.json", "w", encoding="utf-8") as f:
            json.dump(self.term_vocab, f, ensure_ascii=False)

        np.save(cd / "term_matrix.npy", self.term_matrix)

        (cd / "term_index.json").write_text(json.dumps(self.term_index, ensure_ascii=False), encoding="utf-8")

        with open(cd / "term_graph.pkl", "wb") as f:
            pickle.dump(self.term_graph, f)

        with open(cd / "job_ids.json", "w", encoding="utf-8") as f:
            json.dump(self.job_ids, f, ensure_ascii=False)

        np.save(cd / "job_matrix.npy", self.job_matrix)

    # -------------------------------------------------
    # 1. TERM EXTRACTION (NO LABELS AVAILABLE)
    # -------------------------------------------------
    def _extract_terms(self, text: str):
        text = text.lower()
        tokens = re.findall(r"[a-zäöüß]+", text)

        stop = {
            "und", "oder", "für", "mit", "eine", "einer", "einem",
            "der", "die", "das", "im", "in", "am", "bei", "als",
            "ich", "suche", "stelle", "vollzeit", "teilzeit"
        }

        tokens = [t for t in tokens if t not in stop and len(t) >= self.min_term_len]
        bigrams = [" ".join(tokens[i:i + 2]) for i in range(len(tokens) - 1)]

        return set(tokens + bigrams)

    # -------------------------------------------------
    # 2. BUILD GRAPH
    # -------------------------------------------------
    def _build(self, corpus):

        all_terms = set()
        for doc_id, doc in tqdm(corpus.items(), desc="Extracting terms", unit="job"):
            text = doc.get("text", "")
            self.jobs[doc_id] = text

            terms = self._extract_terms(text)
            self.job_terms[doc_id] = terms      # keep as set (fast intersections)
            all_terms.update(terms)

        # -------------------------
        # TERM EMBEDDINGS (batch encode once)
        # -------------------------
        self.term_vocab = list(all_terms)
        self.term_index = {t: i for i, t in enumerate(self.term_vocab)}

        if self.term_vocab:
            self.term_matrix = self.model.encode(
                self.term_vocab,
                normalize_embeddings=True,
                batch_size=256,
                show_progress_bar=True,
            ).astype(np.float32)
        else:
            self.term_matrix = np.zeros((0, 1), dtype=np.float32)

        # -------------------------
        # TERM GRAPH
        # -------------------------
        backend = self._resolve_ann_backend()
        if backend == "faiss":
            self._build_term_graph_faiss(top_k=self.ann_top_k)
        else:
            self._build_term_graph_chunked(chunk_size=1024)

        # -------------------------
        # JOB EMBEDDINGS (batch encode once, store as matrix for fast retrieval)
        # -------------------------
        self.job_ids = list(self.jobs.keys())
        job_texts = [self.jobs[jid] for jid in self.job_ids]

        if job_texts:
            self.job_matrix = self.model.encode(
                job_texts,
                normalize_embeddings=True,
                batch_size=64,
                show_progress_bar=True,
            ).astype(np.float32)
        else:
            self.job_matrix = np.zeros((0, 1), dtype=np.float32)

    def _resolve_ann_backend(self):
        if self.ann_backend == "exact":
            return "exact"
        if self.ann_backend == "faiss":
            if not _FAISS_AVAILABLE:
                raise ImportError(
                    "ann_backend='faiss' requested but faiss is not installed. "
                    "Install with `pip install faiss-cpu` (or faiss-gpu)."
                )
            return "faiss"
        # auto
        if _FAISS_AVAILABLE and len(self.term_vocab) >= self.ann_threshold_vocab:
            return "faiss"
        return "exact"

    def _build_term_graph_faiss(self, top_k=50):
        """
        ANN-based term graph construction using FAISS.
        Instead of computing all n^2 pairwise similarities, builds an HNSW
        index over term embeddings and queries each term's top_k nearest
        neighbors. This scales roughly O(n * top_k * log n) instead of O(n^2),
        which matters once the vocabulary grows into the tens of thousands
        (e.g. a large multi-source German job postings corpus).

        Trade-off: HNSW is approximate, so a small fraction of true neighbors
        above sim_threshold_skill may be missed. For exact results on smaller
        vocabularies, use ann_backend="exact".
        """
        n = len(self.term_vocab)
        if n == 0:
            return

        dim = self.term_matrix.shape[1]

        # cosine similarity == inner product since embeddings are normalized
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 80
        index.hnsw.efSearch = 64
        index.add(self.term_matrix)
        self.term_faiss_index = index

        thresh = self.sim_threshold_skill
        # +1 because the nearest neighbor of a term is always itself
        k = min(top_k + 1, n)

        batch_size = 2048
        with tqdm(total=n, desc="Building term graph (FAISS/HNSW)", unit="term") as pbar:
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch = self.term_matrix[start:end]

                sims, idxs = index.search(batch, k)

                for local_i in range(end - start):
                    global_i = start + local_i
                    t1 = self.term_vocab[global_i]

                    for sim, global_j in zip(sims[local_i], idxs[local_i]):
                        if global_j == -1 or global_j == global_i:
                            continue
                        if sim < thresh:
                            continue

                        t2 = self.term_vocab[global_j]
                        sim = float(sim)

                        # symmetric edge; cheap dict overwrite if already present
                        # from the neighbor's own search (keeps the higher of
                        # the two near-identical HNSW similarity estimates)
                        existing = self.term_graph[t1].get(t2)
                        if existing is None or sim > existing:
                            self.term_graph[t1][t2] = sim
                            self.term_graph[t2][t1] = sim

                pbar.update(end - start)
                pbar.set_postfix(edges=sum(len(v) for v in self.term_graph.values()) // 2)

    def _build_term_graph_chunked(self, chunk_size=1024):
        """
        Computes pairwise term similarities in chunks via matrix multiplication
        (cosine sim = dot product, since embeddings are normalized).
        Avoids O(n^2) Python-level np.dot calls; only keeps pairs above threshold.
        """
        n = len(self.term_vocab)
        if n == 0:
            return

        thresh = self.sim_threshold_skill
        n_chunks = (n + chunk_size - 1) // chunk_size

        with tqdm(total=n_chunks, desc="Building term graph", unit="chunk") as pbar:
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                chunk = self.term_matrix[start:end]            # (c, dim)

                # similarity of this chunk against the *upper triangle* remainder
                # only compare chunk rows against terms with index >= start
                sims = chunk @ self.term_matrix[start:].T       # (c, n-start)

                # mask self-similarity and lower triangle within overlapping region
                for local_i in range(end - start):
                    global_i = start + local_i
                    row = sims[local_i]

                    # indices relative to term_matrix[start:]
                    candidate_local_idx = np.where(row >= thresh)[0]

                    for local_j in candidate_local_idx:
                        global_j = start + local_j
                        if global_j <= global_i:
                            continue  # skip self & already-handled pairs

                        sim = float(row[local_j])
                        t1 = self.term_vocab[global_i]
                        t2 = self.term_vocab[global_j]

                        self.term_graph[t1][t2] = sim
                        self.term_graph[t2][t1] = sim

                pbar.update(1)
                pbar.set_postfix(edges=sum(len(v) for v in self.term_graph.values()) // 2)

    # -------------------------------------------------
    # 3. QUERY → TERMS
    # -------------------------------------------------
    def extract_query_terms(self, query: str):
        q_emb = self.model.encode(query, normalize_embeddings=True).astype(np.float32)

        if self.term_matrix.shape[0] == 0:
            return []

        sims = self.term_matrix @ q_emb                     # (n_terms,) single matmul
        idx = np.where(sims >= self.sim_threshold_query)[0]

        scored = sorted(
            ((self.term_vocab[i], float(sims[i])) for i in idx),
            key=lambda x: x[1],
            reverse=True,
        )

        return [t for t, _ in scored]

    # -------------------------------------------------
    # 4. JOB SCORING (GRAPH + EXACT + SEMANTIC) via set operations
    # -------------------------------------------------
    def score_job(self, query_terms, job_id):
        job_terms = self.job_terms[job_id]
        if not query_terms or not job_terms:
            return 0.0

        query_set = set(query_terms)

        # exact matches: O(min(len(a), len(b))) via set intersection
        exact_matches = query_set & job_terms
        score = 2.0 * len(exact_matches)

        # semantic neighbor matches: only look up graph neighbors of query
        # terms not already exact-matched, intersect with job_terms
        for qt in query_set - exact_matches:
            neighbors = self.term_graph.get(qt)
            if not neighbors:
                continue
            # iterate the smaller side for speed
            if len(neighbors) < len(job_terms):
                for jt, sim in neighbors.items():
                    if jt in job_terms:
                        score += sim
            else:
                for jt in job_terms:
                    sim = neighbors.get(jt)
                    if sim is not None:
                        score += sim

        return score / (len(query_terms) + len(job_terms) + 1e-9)

    # -------------------------------------------------
    # 5. RETRIEVAL (single query encode + batched dense similarity)
    # -------------------------------------------------
    def retrieve(self, query, top_k=5):
        if not self.job_ids:
            return []

        query_terms = self.extract_query_terms(query)
        q_emb = self.model.encode(query, normalize_embeddings=True).astype(np.float32)

        # batched dense similarity for ALL jobs in one matmul instead of a loop
        dense_scores = self.job_matrix @ q_emb               # (n_jobs,)

        kg_scores = np.fromiter(
            (self.score_job(query_terms, jid) for jid in self.job_ids),
            dtype=np.float32,
            count=len(self.job_ids),
        )

        final_scores = 0.6 * kg_scores + 0.4 * dense_scores

        top_idx = np.argpartition(-final_scores, min(top_k, len(final_scores) - 1))[:top_k]
        top_idx = top_idx[np.argsort(-final_scores[top_idx])]

        return [(self.job_ids[i], float(final_scores[i])) for i in top_idx]

    # -------------------------------------------------
    # 6. BATCH RETRIEVAL (e.g. for BEIR-style evaluation over many queries)
    # -------------------------------------------------
    def retrieve_batch(self, queries: dict, top_k=5):
        """
        queries: dict of {query_id: query_text}
        Returns: dict of {query_id: [(job_id, score), ...]}
        Shows a progress bar since BEIR eval runs can involve thousands of queries.
        """
        results = {}
        for qid, qtext in tqdm(queries.items(), desc="Retrieving", unit="query"):
            results[qid] = self.retrieve(qtext, top_k=top_k)
        return results