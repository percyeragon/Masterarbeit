import os
import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer


class DenseRetriever:

    def __init__(self, corpus, cache_path=None, device=None):
        self.corpus = corpus
        self.doc_ids = list(corpus.keys())
        self.texts = [corpus[cid]["text"] for cid in self.doc_ids]

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer("BAAI/bge-m3", device=self.device)

        self.embeddings = self._load_or_encode_corpus(cache_path)
        self.dim = self.embeddings.shape[1]

        self.index = faiss.IndexFlatIP(self.dim)
        if self.device == "cuda" and hasattr(faiss, "StandardGpuResources"):
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
        self.index.add(self.embeddings)

    def _load_or_encode_corpus(self, cache_path):
        if cache_path and os.path.exists(cache_path):
            print(f"Loading cached embeddings from {cache_path}...")
            return np.load(cache_path)

        print("Encoding corpus...")
        embeddings = self.model.encode(
            self.texts,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)  # <-- Fix
            np.save(cache_path, embeddings)
            print(f"Embeddings cached at {cache_path}")

        return embeddings

    def _encode_queries(self, queries):
        return self.model.encode(
            queries,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

    def search(self, query, k=10):
        return [doc_id for doc_id, _ in self.search_with_scores(query, k)]

    def search_with_scores(self, query, k=10):
        q_emb = self._encode_queries([query])
        scores, idx = self.index.search(q_emb, k)

        return [
            (self.doc_ids[i], float(score))
            for i, score in zip(idx[0], scores[0])
        ]

    def search_batch_with_scores(self, queries, k=10):
        """Effizientes Batch-Searching für viele Queries (z.B. BEIR-Evaluation)."""
        q_emb = self._encode_queries(queries)
        scores, idx = self.index.search(q_emb, k)

        results = []
        for query_scores, query_idx in zip(scores, idx):
            results.append([
                (self.doc_ids[i], float(score))
                for i, score in zip(query_idx, query_scores)
            ])
        return results