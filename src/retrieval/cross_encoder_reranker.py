from sentence_transformers import CrossEncoder
import numpy as np


class CrossEncoderReranker:

    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):

        self.model = CrossEncoder(model_name)

    def rerank(self, query, corpus, doc_ids, top_k=10):

        pairs = []

        for doc_id in doc_ids:
            text = corpus[doc_id]["text"]
            pairs.append((query, text))

        scores = self.model.predict(pairs)

        ranked = sorted(
            zip(doc_ids, scores),
            key=lambda x: x[1],
            reverse=True
        )

        return [doc_id for doc_id, _ in ranked[:top_k]]