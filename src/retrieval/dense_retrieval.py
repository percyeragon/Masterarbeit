import os
import json
import hashlib
from pathlib import Path

import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer


def _doc_text_hash(doc: dict) -> str:
    """Hash über die für das Embedding relevanten Felder (title + text)."""
    payload = (doc.get("title", "") or "") + "\x00" + (doc.get("text", "") or "")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DenseRetriever:

    def __init__(self, corpus, cache_path=None, device=None):
        self.corpus = corpus
        self.doc_ids = list(corpus.keys())
        self.texts = [corpus[cid]["text"] for cid in self.doc_ids]

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer("BAAI/bge-m3", device=self.device)

        # Optional shared QueryEmbeddingCache, set by the caller once it
        # exists (see query_embedding_cache.py), so a query encoded here can
        # be reused by e.g. the KG reranker instead of re-encoded.
        self.query_cache = None

        self.embeddings = self._load_or_encode_corpus_incremental(cache_path)
        self.dim = self.embeddings.shape[1]

        self.index = faiss.IndexFlatIP(self.dim)
        if self.device == "cuda" and hasattr(faiss, "StandardGpuResources"):
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
        self.index.add(self.embeddings)

    # =====================================================
    # Inkrementelles Laden / Encoden
    # =====================================================

    def _cache_paths(self, cache_path):
        cache_path = Path(cache_path)
        return {
            "emb": cache_path,
            "ids": cache_path.with_name(cache_path.stem + "_ids.json"),
            "hashes": cache_path.with_name(cache_path.stem + "_hashes.json"),
            # Notfall-Dump direkt nach dem teuren Encoding, BEVOR irgendein
            # Merge/Diff/Rename passiert. Falls danach etwas schiefgeht
            # (Bug, Diskfehler, Stromausfall...), liegen die frisch
            # berechneten Embeddings trotzdem sicher auf der Platte und
            # müssen nicht neu encodiert werden.
            "raw_dump": cache_path.with_name(cache_path.stem + "_raw_dump.npz"),
        }

    def _load_or_encode_corpus_incremental(self, cache_path):
        if not cache_path:
            print("Kein cache_path angegeben, encode kompletten Korpus ohne Caching...")
            return self._encode_texts(self.texts)

        paths = self._cache_paths(cache_path)
        current_hashes = {cid: _doc_text_hash(self.corpus[cid]) for cid in self.doc_ids}

        old_ids, old_hashes, old_embeddings = self._load_cache(paths)

        if old_embeddings is None:
            # Kein Cache vorhanden -> voller Encode
            print("Kein Cache gefunden, encode kompletten Korpus...")
            embeddings = self._encode_texts(self.texts)
            self._dump_raw(paths, self.doc_ids, embeddings)  # Sofort-Absicherung
            self._save_cache(paths, self.doc_ids, current_hashes, embeddings)
            return embeddings

        # Diff berechnen: neu / geändert / entfernt
        old_id_set = set(old_ids)
        new_id_set = set(self.doc_ids)

        added = [cid for cid in self.doc_ids if cid not in old_id_set]
        changed = [
            cid for cid in self.doc_ids
            if cid in old_id_set and old_hashes.get(cid) != current_hashes[cid]
        ]
        removed = old_id_set - new_id_set

        to_encode = added + changed

        print(
            f"Korpus-Diff: {len(added)} neu, {len(changed)} geändert, "
            f"{len(removed)} entfernt (von {len(self.doc_ids)} Docs gesamt)."
        )

        if not to_encode and not removed:
            print("Keine Änderungen erkannt, verwende bestehenden Cache.")
            lookup = dict(zip(old_ids, old_embeddings))
            embeddings = np.stack([lookup[cid] for cid in self.doc_ids])
            return embeddings

        lookup = dict(zip(old_ids, old_embeddings))

        if to_encode:
            new_texts = [self.corpus[cid]["text"] for cid in to_encode]
            new_vecs = self._encode_texts(new_texts)
            # Sofort-Absicherung NUR der neu berechneten Vektoren, bevor
            # überhaupt mit dem alten Cache gemerged wird. Falls der Merge
            # oder das finale Speichern scheitert, ist wenigstens der
            # teure Encoding-Schritt nicht verloren.
            self._dump_raw(paths, to_encode, new_vecs)
            for cid, vec in zip(to_encode, new_vecs):
                lookup[cid] = vec

        for cid in removed:
            lookup.pop(cid, None)

        embeddings = np.stack([lookup[cid] for cid in self.doc_ids])

        self._save_cache(paths, self.doc_ids, current_hashes, embeddings)
        self._clear_raw_dump(paths)  # Cache erfolgreich geschrieben -> Dump nicht mehr nötig
        return embeddings

    def _encode_texts(self, texts):
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        return self.model.encode(
            texts,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    def _load_cache(self, paths):
        if not (paths["emb"].exists() and paths["ids"].exists() and paths["hashes"].exists()):
            return None, None, None
        try:
            embeddings = np.load(paths["emb"])
            with open(paths["ids"], "r", encoding="utf-8") as f:
                ids = json.load(f)
            with open(paths["hashes"], "r", encoding="utf-8") as f:
                hashes = json.load(f)
            if len(ids) != embeddings.shape[0]:
                print("Cache inkonsistent (ids/embeddings-Länge weicht ab), verwerfe Cache.")
                return None, None, None
            return ids, hashes, embeddings
        except Exception as e:
            print(f"Cache konnte nicht geladen werden ({e}), verwerfe Cache.")
            return None, None, None

    def _dump_raw(self, paths, ids, embeddings):
        """
        Schreibt frisch encodierte Vektoren + zugehörige ids als reinen
        Notfall-Dump weg (npz, ein einziger Schreibvorgang, kein Rename-
        Tanz). Dient NUR der Wiederherstellung nach einem Crash -- wird
        nach erfolgreichem _save_cache() wieder gelöscht.
        """
        paths["raw_dump"].parent.mkdir(parents=True, exist_ok=True)
        try:
            np.savez(paths["raw_dump"], ids=np.array(ids, dtype=object), embeddings=embeddings)
            print(f"Notfall-Dump geschrieben: {paths['raw_dump']} ({len(ids)} Vektoren)")
        except Exception as e:
            # Der Dump ist best-effort -- ein Fehler hier darf den
            # eigentlichen Ablauf nicht stoppen, aber er MUSS laut sein.
            print(f"WARNUNG: Notfall-Dump konnte nicht geschrieben werden: {e}")

    def _clear_raw_dump(self, paths):
        try:
            if paths["raw_dump"].exists():
                paths["raw_dump"].unlink()
        except Exception as e:
            print(f"WARNUNG: Notfall-Dump konnte nicht aufgeräumt werden: {e}")

    def _save_cache(self, paths, ids, hashes, embeddings):
        paths["emb"].parent.mkdir(parents=True, exist_ok=True)

        tmp_emb = paths["emb"].with_name(paths["emb"].name + ".tmp")
        tmp_ids = paths["ids"].with_suffix(".tmp")
        tmp_hashes = paths["hashes"].with_suffix(".tmp")

        # WICHTIG: np.save() einen offenen File-Handle übergeben statt
        # eines Pfads/Strings. Bei einem reinen Pfad hängt numpy ".npy"
        # an, wenn der Dateiname nicht schon darauf endet -- unser
        # tmp-Pfad endet aber auf ".npy.tmp", nicht auf ".npy", also
        # würde numpy sonst "dense_embeddings.npy.tmp.npy" schreiben und
        # der nachfolgende os.replace() auf den ursprünglich gemeinten
        # tmp-Pfad würde mit FileNotFoundError scheitern (genau der Bug,
        # der hier den Prozess nach 2h Encoding hat abstürzen lassen).
        with open(tmp_emb, "wb") as f:
            np.save(f, embeddings)
        os.replace(tmp_emb, paths["emb"])

        with open(tmp_ids, "w", encoding="utf-8") as f:
            json.dump(ids, f)
        os.replace(tmp_ids, paths["ids"])

        with open(tmp_hashes, "w", encoding="utf-8") as f:
            json.dump(hashes, f)
        os.replace(tmp_hashes, paths["hashes"])

        print(f"Cache aktualisiert: {paths['emb']}")

    # =====================================================
    # Unverändert
    # =====================================================

    def _encode_queries(self, queries):
        return self.model.encode(
            queries,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

    def search(self, query, k=10):
        return [doc_id for doc_id, _ in self.search_with_scores(query, k)]

    def search_with_scores(self, query, k=10):
        if self.query_cache is not None:
            q_emb = self.query_cache.get(query).reshape(1, -1)
        else:
            q_emb = self._encode_queries([query])
        scores, idx = self.index.search(q_emb, k)
        return [
            (self.doc_ids[i], float(score))
            for i, score in zip(idx[0], scores[0])
        ]

    def search_batch_with_scores(self, queries, k=10):
        q_emb = self._encode_queries(queries)
        scores, idx = self.index.search(q_emb, k)
        results = []
        for query_scores, query_idx in zip(scores, idx):
            results.append([
                (self.doc_ids[i], float(score))
                for i, score in zip(query_idx, query_scores)
            ])
        return results