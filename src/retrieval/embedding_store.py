import hashlib
import numpy as np
from pathlib import Path

def doc_content_hash(doc: dict) -> str:
    """Hash über die für das Embedding relevanten Felder."""
    text = (doc.get("title", "") + doc.get("text", "") + doc.get("Aufgabenbereich", ""))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingStore:
    """Persistenter Cache: doc_id -> (hash, embedding). Ermöglicht inkrementelles Update."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.ids_path = cache_dir / "doc_ids.npy"
        self.hash_path = cache_dir / "doc_hashes.npy"
        self.emb_path = cache_dir / "dense_embeddings.npy"
        self.doc_ids: list[str] = []
        self.hashes: dict[str, str] = {}
        self.embeddings: np.ndarray | None = None
        self._load()

    def _load(self):
        if self.ids_path.exists() and self.emb_path.exists():
            ids = np.load(self.ids_path, allow_pickle=True).tolist()
            hashes = np.load(self.hash_path, allow_pickle=True).tolist()
            self.doc_ids = ids
            self.hashes = dict(zip(ids, hashes))
            self.embeddings = np.load(self.emb_path)

    def diff(self, corpus: dict) -> tuple[list[str], list[str], list[str]]:
        """Gibt (neue, geänderte, gelöschte) doc_ids zurück."""
        current_hashes = {doc_id: doc_content_hash(doc) for doc_id, doc in corpus.items()}
        old_ids = set(self.hashes.keys())
        new_ids = set(current_hashes.keys())

        added = list(new_ids - old_ids)
        removed = list(old_ids - new_ids)
        changed = [
            doc_id for doc_id in (new_ids & old_ids)
            if current_hashes[doc_id] != self.hashes[doc_id]
        ]
        return added, changed, removed

    def update(self, corpus: dict, embed_fn):
        """embed_fn: Callable[[list[str texts]], np.ndarray] - nur für neue/geänderte Docs."""
        added, changed, removed = self.diff(corpus)
        to_embed = added + changed

        if not to_embed and not removed:
            logger.info("Keine Änderungen im Korpus erkannt, Cache bleibt unverändert.")
            return

        logger.info(
            "Korpus-Diff: %d neu, %d geändert, %d entfernt (von %d Docs gesamt)",
            len(added), len(changed), len(removed), len(corpus),
        )

        old_lookup = dict(zip(self.doc_ids, self.embeddings)) if self.embeddings is not None else {}

        # Neue Embeddings nur für tatsächlich geänderte/neue Docs berechnen
        if to_embed:
            texts = [corpus[doc_id].get("text", "") for doc_id in to_embed]
            new_vecs = embed_fn(texts)  # teurer BGE-M3-Call, aber nur für Diff-Menge
            for doc_id, vec in zip(to_embed, new_vecs):
                old_lookup[doc_id] = vec

        # Entfernte Docs aus Lookup entfernen
        for doc_id in removed:
            old_lookup.pop(doc_id, None)

        # Finale Reihenfolge = aktuelle Korpus-Reihenfolge
        final_ids = list(corpus.keys())
        final_embeddings = np.stack([old_lookup[doc_id] for doc_id in final_ids])
        final_hashes = [doc_content_hash(corpus[doc_id]) for doc_id in final_ids]

        self._save_atomic(final_ids, final_hashes, final_embeddings)
        self.doc_ids, self.hashes, self.embeddings = (
            final_ids, dict(zip(final_ids, final_hashes)), final_embeddings
        )

    def _save_atomic(self, ids, hashes, embeddings):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_ids = self.ids_path.with_suffix(".tmp.npy")
        tmp_hash = self.hash_path.with_suffix(".tmp.npy")
        tmp_emb = self.emb_path.with_suffix(".tmp.npy")

        np.save(tmp_ids, np.array(ids, dtype=object))
        np.save(tmp_hash, np.array(hashes, dtype=object))
        np.save(tmp_emb, embeddings)

        tmp_ids.rename(self.ids_path)
        tmp_hash.rename(self.hash_path)
        tmp_emb.rename(self.emb_path)