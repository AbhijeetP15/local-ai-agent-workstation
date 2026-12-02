"""Retrieval-augmented generation over workspace documents, backed by ChromaDB.

Documents are split into overlapping chunks, embedded with Chroma's default
local ONNX model (all-MiniLM-L6-v2, no API calls) and stored in a persistent
collection. Re-ingesting a file replaces its old chunks, so the index never
holds stale copies.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import chromadb

from .tools.sandbox import display_path

INDEXED_SUFFIXES = {".md", ".txt", ".rst", ".py"}
COLLECTION = "workspace_docs"


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split on paragraph boundaries, packing paragraphs into ~``size`` character chunks."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        while len(para) > size:  # hard-split very long paragraphs
            head, para = para[:size], para[size - overlap :]
            if current:
                chunks.append(current)
                current = ""
            chunks.append(head)
        if current and len(current) + len(para) + 2 > size:
            chunks.append(current)
            current = current[-overlap:] + "\n\n" + para if overlap else para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


class KnowledgeBase:
    def __init__(self, persist_dir: Path | None, embedding_function=None):
        if persist_dir is None:
            self._client = chromadb.EphemeralClient()
        else:
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir))
        kwargs = {"metadata": {"hnsw:space": "cosine"}}
        if embedding_function is not None:
            kwargs["embedding_function"] = embedding_function
        self.collection = self._client.get_or_create_collection(COLLECTION, **kwargs)

    def add_document(self, source: str, text: str) -> int:
        """Index ``text`` under ``source``; returns the number of chunks stored."""
        self.collection.delete(where={"source": source})
        chunks = chunk_text(text)
        if not chunks:
            return 0
        ids = [hashlib.sha1(f"{source}:{i}".encode()).hexdigest() for i in range(len(chunks))]
        self.collection.add(
            ids=ids,
            documents=chunks,
            metadatas=[{"source": source, "chunk": i} for i in range(len(chunks))],
        )
        return len(chunks)

    def ingest_directory(self, root: Path, subdir: str = "docs") -> dict[str, int]:
        base = Path(root) / subdir
        counts: dict[str, int] = {}
        if not base.exists():
            return counts
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix.lower() in INDEXED_SUFFIXES:
                source = display_path(root, path)
                counts[source] = self.add_document(source, path.read_text(encoding="utf-8", errors="ignore"))
        return counts

    def query(self, question: str, k: int = 4) -> list[dict]:
        total = self.collection.count()
        if total == 0:
            return []
        res = self.collection.query(query_texts=[question], n_results=min(k, total))
        return [
            {"source": meta["source"], "chunk": meta["chunk"], "score": round(1 - dist, 3), "text": doc}
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0], strict=False)
        ]

    def sources(self) -> list[str]:
        metas = self.collection.get(include=["metadatas"])["metadatas"] or []
        return sorted({m["source"] for m in metas})
