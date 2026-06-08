def bm25_search(query, k=10):
    scores = bm25.get_scores(tokenize(query))
    top_k_idx = np.argsort(scores)[::-1][:k]
    return [corpus_ids[i] for i in top_k_idx]
