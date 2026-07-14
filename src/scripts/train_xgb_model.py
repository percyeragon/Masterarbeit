# scripts/train_xgb_model.py
import json
from pathlib import Path

from src.retrieval.bm25_retrieval import BM25Retriever
from src.retrieval.dense_retrieval import DenseRetriever
from src.rerank.ltr_dataset import LTRDatasetBuilder
from src.rerank.xgb_fusion import XGBFusionModel

DATASET_DIR = Path("data/processed/jobs_interamt_expert")
MODEL_OUT = Path("models/xgb_fusion.json")


def load_jsonl(path):
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            data[item["_id"]] = item
    return data


def load_qrels(path):
    qrels = {}
    with open(path, "r", encoding="utf-8") as f:
        next(f)
        for line in f:
            qid, docid, score = line.strip().split("\t")
            qrels.setdefault(qid, {})[docid] = float(score)
    return qrels


def main():
    corpus = load_jsonl(DATASET_DIR / "corpus.jsonl")
    queries = load_jsonl(DATASET_DIR / "queries.jsonl")
    qrels = load_qrels(DATASET_DIR / "qrels" / "train.tsv")

    # Defensiv: nur die Queries übergeben, die tatsächlich im Train-Split sind,
    # falls LTRDatasetBuilder.build() nicht selbst nach qrels.keys() filtert
    queries = {qid: q for qid, q in queries.items() if qid in qrels}

    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus)

    builder = LTRDatasetBuilder(bm25=bm25, dense=dense, corpus=corpus, qrels=qrels)
    X, y, group = builder.build(queries, candidate_k=50)
    
    model = XGBFusionModel()
    model.train(X, y, group=group)

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_OUT)
    print(f"Modell gespeichert unter {MODEL_OUT}")


if __name__ == "__main__":
    main()