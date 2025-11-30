from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import chromadb

try:
    import numpy as np
except Exception:
    np = None

try:
    import tiktoken
except Exception:
    tiktoken = None

from rag.config import settings


@dataclass
class CollectionStats:
    name: str

    total_vectors: int
    total_documents: int

    dim: Optional[int]

    avg_doc_length_chars: float
    unique_sources: int
    source_counts: Dict[str, int]

    total_tokens: int
    avg_tokens_per_doc: float


class RagStats:
    def __init__(self, persist_directory: Optional[str] = None):
        self.persist_directory = persist_directory or str(settings.chroma_db_path)
        self.client = chromadb.PersistentClient(path=self.persist_directory)

    def list_collections(self) -> List[str]:
        return [c.name for c in self.client.list_collections()]

    def compute_stats_full(self, collection_name: str) -> CollectionStats:
        coll = self.client.get_collection(name=collection_name)

        res = coll.get(include=["documents", "metadatas"], limit=None)

        docs = res.get("documents") or []
        metas = res.get("metadatas") or []

        total_documents = len(docs)
        try:
            total_vectors = coll.count()
        except Exception:
            total_vectors = total_documents

        dim = None
        try:
            embs_sample = coll.get(include=["embeddings"], limit=1)
            e = embs_sample.get("embeddings")
            if e is not None and len(e) > 0:
                dim = len(e[0])
        except Exception:
            pass

        lengths = [len(d or "") for d in docs]
        avg_doc_length_chars = sum(lengths) / len(lengths) if lengths else 0.0

        source_counts: Dict[str, int] = {}
        for m in metas:
            if not isinstance(m, dict):
                continue
            src = m.get("source", "unknown")
            source_counts[src] = source_counts.get(src, 0) + 1

        unique_sources = len(source_counts)

        total_tokens = 0
        avg_tokens_per_doc = 0.0

        if tiktoken is not None:
            enc = tiktoken.get_encoding("cl100k_base")
            token_counts = [len(enc.encode(d or "")) for d in docs]
            total_tokens = sum(token_counts)
            if total_documents > 0:
                avg_tokens_per_doc = total_tokens / total_documents

        return CollectionStats(
            name=collection_name,
            total_vectors=total_vectors,
            total_documents=total_documents,
            dim=dim,
            avg_doc_length_chars=avg_doc_length_chars,
            unique_sources=unique_sources,
            source_counts=source_counts,
            total_tokens=total_tokens,
            avg_tokens_per_doc=avg_tokens_per_doc,
        )

    def embeddings_for_pca(
        self,
        collection_name: str,
        limit: int = 1000,
    ) -> Optional["np.ndarray"]:
        if np is None:
            return None

        coll = self.client.get_collection(name=collection_name)
        res = coll.get(include=["embeddings"], limit=limit)

        embs = res.get("embeddings")
        if embs is None:
            return None

        return np.array(embs, dtype="float32")
