from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Tuple, Dict, Optional, Any

import chromadb

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import BaseTool, Tool

from rag.config import settings

EMBED_DIM_TO_MODEL: Dict[int, str] = {
    1536: "text-embedding-3-small",
    3072: "text-embedding-3-large",
}


def _normalize_emb(emb: Any) -> List[float]:
    if emb is None:
        return []
    if isinstance(emb, list):
        return emb
    if isinstance(emb, tuple):
        return list(emb)
    try:
        return list(emb)
    except Exception as e:
        raise RuntimeError(f"Cannot normalize embedding of type {type(emb)}: {e}") from e


@lru_cache(maxsize=64)
def _embedding_model_for_collection(
    persist_directory: str,
    collection_name: str,
) -> str:
    client = chromadb.PersistentClient(path=persist_directory)

    try:
        collection = client.get_collection(name=collection_name)
    except Exception as e:
        raise RuntimeError(
            f"Cannot open collection '{collection_name}' in '{persist_directory}': {e}"
        ) from e

    try:
        res = collection.get(include=["embeddings"], limit=1)
    except Exception as e:
        raise RuntimeError(
            f"Failed to read embeddings for collection '{collection_name}': {e}"
        ) from e

    embeddings = res.get("embeddings", None)

    if embeddings is None or len(embeddings) == 0:
        raise RuntimeError(
            f"Collection '{collection_name}' contains no embeddings; cannot infer dimension."
        )

    emb0 = _normalize_emb(embeddings[0])

    if len(emb0) == 0:
        raise RuntimeError(
            f"Collection '{collection_name}' returned empty embeddings; cannot infer dimension."
        )

    dim = len(emb0)

    model = EMBED_DIM_TO_MODEL.get(dim)
    if not model:
        raise RuntimeError(
            f"Unsupported embedding dimension {dim} for collection '{collection_name}'. "
            f"Add a mapping for {dim} in EMBED_DIM_TO_MODEL in rag/rag_tool.py."
        )

    return model


@dataclass
class MatrixSpecRAG:
    collection_name: str
    llm_model: str
    persist_directory: str
    k: int = settings.top_k
    embedding_model: Optional[str] = None

    def _vectorstore(self) -> Chroma:
        model_name = (
            self.embedding_model
            or _embedding_model_for_collection(
                self.persist_directory,
                self.collection_name,
            )
        )

        embeddings = OpenAIEmbeddings(model=model_name)

        return Chroma(
            embedding_function=embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
        )

    def retrieve(self, question: str):
        retriever = self._vectorstore().as_retriever(
            search_kwargs={"k": self.k}
        )
        return retriever.invoke(question)

    def answer_with_sources(self, question: str) -> Tuple[str, List]:
        docs = self.retrieve(question)
        context = "\n\n".join(d.page_content for d in docs)

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Answer strictly from the Matrix specification stored in the "
                    "Chroma collection. If the answer is not in the spec, say you "
                    "don't know. Include relevant URLs or sources from metadata when "
                    "available. Be concise and technical.",
                ),
                (
                    "human",
                    "Question: {question}\n\nRelevant spec snippets:\n{context}",
                ),
            ]
        )

        llm = ChatOpenAI(model=self.llm_model)
        chain = prompt | llm | StrOutputParser()
        answer = chain.invoke({"question": question, "context": context})

        return answer, docs


def build_matrix_spec_rag_tool(
    collection_name: str,
    llm_model: str,
    persist_directory: str,
    embedding_model_override: Optional[str] = None,
) -> BaseTool:

    def _rag_fn(question: str) -> str:
        rag = MatrixSpecRAG(
            collection_name=collection_name,
            llm_model=llm_model,
            persist_directory=persist_directory,
            embedding_model=embedding_model_override,
        )
        answer, docs = rag.answer_with_sources(question)

        lines: List[str] = []
        lines.append(answer.strip())
        lines.append("\n--- Retrieved chunks (debug) ---")
        for i, d in enumerate(docs, start=1):
            meta = d.metadata or {}
            src = meta.get("source", "unknown")
            url = meta.get("url")
            lines.append(f"CHUNK {i}")
            lines.append(f"  source: {src}")
            if url:
                lines.append(f"  url   : {url}")
            lines.append(f"  length: {len(d.page_content)} chars")
            lines.append("")
        return "\n".join(lines).strip()

    return Tool(
        name="matrix_spec_rag",
        description=(
            "Answer questions about the Matrix specification using a RAG pipeline "
            f"backed by Chroma collection '{collection_name}' in '{persist_directory}'. "
            "Embeddings are matched to the collection's trained dimension. "
            "The response also includes a debug section listing retrieved chunks."
        ),
        func=_rag_fn,
    )
