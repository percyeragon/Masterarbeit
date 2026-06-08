import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import defaultdict

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss

# =========================
# LOAD DATA
# =========================

def load_jsonl(path):
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            data[item["_id"]] = item
    return data


def load_qrels(path):
    qrels = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        next(f)
        for line in f:
            qid, docid, score = line.strip().split("\t")
            qrels[qid][docid] = int(score)
    return qrels


corpus = load_jsonl("data/processed/jobs_beir_natural/corpus.jsonl")
queries = load_jsonl("data/processed/jobs_beir_natural/queries.jsonl")
qrels = load_qrels("data/processed/jobs_beir_natural/qrels/test.tsv")

corpus_ids = list(corpus.keys())
query_ids = list(queries.keys())

# =========================
# TEXT PREP
# =========================

def tokenize(text):
    return text.lower().split()

corpus_texts = [corpus[cid]["text"] for cid in corpus_ids]
tokenized_corpus = [tokenize(t) for t in corpus_texts]

# =========================
# BM25
# =========================

bm25 = BM25Okapi(tokenized_corpus)


def bm25_search(query, k=10):
    scores = bm25.get_scores(tokenize(query))
    top_k_idx = np.argsort(scores)[::-1][:k]
    return [corpus_ids[i] for i in top_k_idx]

# =========================
# DENSE RETRIEVAL
# =========================

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

corpus_embeddings = model.encode(corpus_texts, show_progress_bar=True)

index = faiss.IndexFlatIP(corpus_embeddings.shape[1])
faiss.normalize_L2(corpus_embeddings)
index.add(corpus_embeddings)


def dense_search(query, k=10):
    q_emb = model.encode([query])
    faiss.normalize_L2(q_emb)

    scores, idx = index.search(q_emb, k)
    return [corpus_ids[i] for i in idx[0]]

# =========================
# HYBRID RETRIEVAL
# =========================

def rrf_fusion(bm25_results, dense_results, k=60, top_k=10):
    scores = {}

    def add_results(results, weight=1):
        for rank, doc_id in enumerate(results):
            scores[doc_id] = scores.get(doc_id, 0) + weight * (1 / (k + rank + 1))

    add_results(bm25_results)
    add_results(dense_results)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked[:top_k]]

def hybrid_search(query, k=10):
    bm25_res = bm25_search(query, k=50)
    dense_res = dense_search(query, k=50)

    return rrf_fusion(bm25_res, dense_res, k=60, top_k=k)

    # =========================
# METRICS
# =========================

def recall_at_k(results, relevant, k):
    return int(any(r in relevant for r in results[:k]))


def mrr_at_k(results, relevant, k):
    for i, doc in enumerate(results[:k]):
        if doc in relevant:
            return 1 / (i + 1)
    return 0


def ndcg_at_k(results, relevant, k):
    dcg = 0
    for i, doc in enumerate(results[:k]):
        if doc in relevant:
            dcg += 1 / np.log2(i + 2)

    ideal_dcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal_dcg if ideal_dcg > 0 else 0

# =========================
# EVALUATION LOOP
# =========================

def evaluate(search_fn, k=10):
    recall_scores = []
    mrr_scores = []
    ndcg_scores = []

    for qid in tqdm(query_ids):
        query = queries[qid]["text"]
        relevant = set(qrels[qid].keys())

        results = search_fn(query, k)

        recall_scores.append(recall_at_k(results, relevant, k))
        mrr_scores.append(mrr_at_k(results, relevant, k))
        ndcg_scores.append(ndcg_at_k(results, relevant, k))

    return {
        f"Recall@{k}": np.mean(recall_scores),
        f"MRR@{k}": np.mean(mrr_scores),
        f"nDCG@{k}": np.mean(ndcg_scores),
    }

# =========================
# RUN
# =========================

print("\nBM25 Evaluation...")
bm25_results = evaluate(bm25_search)

print("\nDense Evaluation...")
dense_results = evaluate(dense_search)

print("\nHybrid (BM25 + Dense + RRF)...")
hybrid_results = evaluate(hybrid_search)

# =========================
# RESULTS
# =========================

print("\n=== FINAL RESULTS ===")
print("BM25   :", bm25_results)
print("Dense  :", dense_results)
print("Hybrid :", hybrid_results)