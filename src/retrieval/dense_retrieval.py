import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class DenseRetriever:

    def __init__(self, corpus):

        self.corpus = corpus
        self.doc_ids = list(corpus.keys())
        self.texts = [corpus[cid]["text"] for cid in self.doc_ids]

        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
             # fallback automatisch CPU falls nicht vorhanden
        )

        print("Encoding corpus...")

        self.embeddings = self.model.encode(
            self.texts,
            batch_size=64,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        self.dim = self.embeddings.shape[1]

        faiss.normalize_L2(self.embeddings)

        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(self.embeddings)

    def search(self, query, k=10):

        q_emb = self.model.encode(
            [query],
            convert_to_numpy=True
        )

        faiss.normalize_L2(q_emb)

        scores, idx = self.index.search(q_emb, k)

        return [self.doc_ids[i] for i in idx[0]]


    def search_with_scores(self, query, k=10):

        q_emb = self.model.encode(
            [query],
            convert_to_numpy=True
        )

        faiss.normalize_L2(q_emb)

        scores, idx = self.index.search(q_emb, k)

        return [
            (
                self.doc_ids[i],
                float(score)
            )
            for i, score in zip(
                idx[0],
                scores[0]
            )
        ]