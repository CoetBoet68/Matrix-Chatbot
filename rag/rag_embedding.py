from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Callable

import tiktoken

from langchain_community.document_loaders import RecursiveUrlLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from rag.config import settings


@dataclass
class EmbeddingConfig:
    source_urls: List[str]
    chroma_db_path: str
    chroma_collection: str
    embedding_model: str = settings.embedding_model
    chunk_size: int = 1200
    chunk_overlap: int = 200
    max_crawl_depth: int = 1000
    max_docs: Optional[int] = None
    max_chunks: Optional[int] = 20000
    batch_size: int = 500


class RagEmbedder:
    def __init__(self, config: EmbeddingConfig):
        if not config.source_urls:
            raise ValueError("At least one source URL is required")
        self.config = config

    def load_documents(
        self,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> List[Any]:
        docs: List[Any] = []
        for url in self.config.source_urls:
            loader = RecursiveUrlLoader(
                url=url,
                max_depth=self.config.max_crawl_depth,
                prevent_outside=True,
                timeout=10,
            )
            for doc in loader.lazy_load():
                docs.append(doc)
                if progress_callback is not None:
                    progress_callback(len(docs), url)

                if self.config.max_docs is not None and len(docs) >= self.config.max_docs:
                    return docs

        return docs

    def chunk_documents(
        self,
        docs: List[Any],
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> List[Any]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )

        chunks: List[Any] = []
        for d in docs:
            doc_chunks = splitter.split_documents([d])
            for c in doc_chunks:
                if "source" not in c.metadata:
                    c.metadata["source"] = c.metadata.get("url", "unknown")
                chunks.append(c)
                if progress_callback is not None:
                    progress_callback(len(chunks))

        return chunks

    def estimate_tokens(self, chunks: List[Any]) -> int:
        enc = tiktoken.get_encoding("cl100k_base")
        total = 0
        for d in chunks:
            total += len(enc.encode(d.page_content))
        return total

    def build_vectorstore(
        self,
        chunks: List[Any],
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Chroma:
        cfg = self.config

        embeddings = OpenAIEmbeddings(model=cfg.embedding_model)

        vs = Chroma(
            collection_name=cfg.chroma_collection,
            embedding_function=embeddings,
            persist_directory=str(cfg.chroma_db_path),
        )

        texts = [c.page_content for c in chunks]
        metadatas = [c.metadata for c in chunks]

        total = len(texts)
        batch_size = cfg.batch_size or 500

        done = 0
        for i in range(0, total, batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_meta = metadatas[i : i + batch_size]

            print(f"[embed] Batch {i // batch_size + 1} — {len(batch_texts)} chunks")
            vs.add_texts(texts=batch_texts, metadatas=batch_meta)

            done += len(batch_texts)
            if progress_callback is not None:
                progress_callback(done, total)

        return vs

    def preflight(
        self,
        doc_progress_cb: Optional[Callable[[int, str], None]] = None,
        chunk_progress_cb: Optional[Callable[[int], None]] = None,
    ) -> Dict[str, Any]:
        print("[preflight] Loading docs ...")
        docs = self.load_documents(progress_callback=doc_progress_cb)
        print(f"[preflight] Loaded {len(docs)} documents")

        print(
            f"[preflight] Chunking with size={self.config.chunk_size}, "
            f"overlap={self.config.chunk_overlap} ..."
        )
        chunks = self.chunk_documents(docs, progress_callback=chunk_progress_cb)
        total_chunks = len(chunks)

        total_tokens = self.estimate_tokens(chunks)
        avg_tokens = total_tokens / total_chunks if total_chunks else 0

        if self.config.max_chunks is not None:
            chunks_to_embed = chunks[: self.config.max_chunks]
        else:
            chunks_to_embed = chunks

        unique_sources = len(set(c.metadata.get("source") for c in chunks))

        return {
            "docs_loaded": len(docs),
            "total_chunks": total_chunks,
            "planned_chunks": len(chunks_to_embed),
            "max_chunks": self.config.max_chunks,
            "total_tokens": total_tokens,
            "avg_tokens_per_chunk": avg_tokens,
            "embedding_model": self.config.embedding_model,
            "chroma_db_path": self.config.chroma_db_path,
            "chroma_collection": self.config.chroma_collection,
            "unique_sources": unique_sources,
        }

    def run_embedding(
        self,
        doc_progress_cb: Optional[Callable[[int, str], None]] = None,
        chunk_progress_cb: Optional[Callable[[int], None]] = None,
        embed_progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        docs = self.load_documents(progress_callback=doc_progress_cb)
        chunks = self.chunk_documents(docs, progress_callback=chunk_progress_cb)

        if self.config.max_chunks is not None:
            chunks_to_embed = chunks[: self.config.max_chunks]
        else:
            chunks_to_embed = chunks

        vs = self.build_vectorstore(
            chunks_to_embed,
            progress_callback=embed_progress_cb,
        )
        count = getattr(getattr(vs, "_collection", None), "count", lambda: None)()
        return {
            "docs_loaded": len(docs),
            "chunks_embedded": len(chunks_to_embed),
            "vectors_in_store": count,
            "chroma_db_path": self.config.chroma_db_path,
            "chroma_collection": self.config.chroma_collection,
        }
