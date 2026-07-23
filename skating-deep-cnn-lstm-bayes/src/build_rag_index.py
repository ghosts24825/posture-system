"""Build a persistent Chroma index for RAG coach feedback."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.rag_feedback import DEFAULT_KNOWLEDGE_BASE_DIR, PROJECT_ROOT, KnowledgeChunk, load_knowledge_chunks


DEFAULT_VECTOR_DIR = PROJECT_ROOT / "vector_store" / "chroma"
DEFAULT_COLLECTION = "skating_coach"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def build_chroma_index(
    knowledge_dir: str | Path = DEFAULT_KNOWLEDGE_BASE_DIR,
    vector_dir: str | Path = DEFAULT_VECTOR_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_provider: str = "local",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> Dict[str, Any]:
    chunks = load_knowledge_chunks(knowledge_dir)
    if not chunks:
        raise ValueError(f"No Markdown knowledge chunks found in {knowledge_dir}")

    client = _create_chroma_client(vector_dir)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        embedding_function=_create_embedding_function(embedding_provider, embedding_model),
        metadata={"description": "Skating coach RAG knowledge base"},
    )

    ids = [_chunk_id(chunk, index) for index, chunk in enumerate(chunks)]
    documents = [chunk.text for chunk in chunks]
    metadatas = [_chunk_metadata(chunk) for chunk in chunks]
    collection.add(ids=ids, documents=documents, metadatas=metadatas)

    return {
        "knowledge_dir": str(Path(knowledge_dir).resolve()),
        "vector_dir": str(Path(vector_dir).resolve()),
        "collection": collection_name,
        "embedding_provider": embedding_provider,
        "embedding_model": embedding_model,
        "chunks": len(chunks),
    }


def _create_chroma_client(vector_dir: str | Path) -> Any:
    import chromadb

    Path(vector_dir).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(vector_dir))


def _create_embedding_function(provider: str, model_name: str) -> Optional[Any]:
    if provider != "local":
        raise ValueError(f"Unsupported embedding provider: {provider}")
    from chromadb.utils import embedding_functions

    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)


def _chunk_metadata(chunk: KnowledgeChunk) -> Dict[str, str]:
    return {
        "source": chunk.source,
        "section": chunk.section,
        "action": chunk.action,
    }


def _chunk_id(chunk: KnowledgeChunk, index: int) -> str:
    digest = hashlib.sha1(f"{chunk.source}:{chunk.section}:{chunk.text}".encode("utf-8")).hexdigest()[:16]
    return f"{index:04d}-{digest}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Chroma vector index for skating coach RAG.")
    parser.add_argument("--knowledge-dir", default=os.getenv("DEEP_RAG_KNOWLEDGE_DIR", str(DEFAULT_KNOWLEDGE_BASE_DIR)))
    parser.add_argument("--vector-dir", default=os.getenv("DEEP_RAG_VECTOR_DIR", str(DEFAULT_VECTOR_DIR)))
    parser.add_argument("--collection", default=os.getenv("DEEP_RAG_COLLECTION", DEFAULT_COLLECTION))
    parser.add_argument("--embedding-provider", default=os.getenv("DEEP_RAG_EMBEDDING_PROVIDER", "local"))
    parser.add_argument("--embedding-model", default=os.getenv("DEEP_RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL))
    args = parser.parse_args()

    result = build_chroma_index(
        knowledge_dir=args.knowledge_dir,
        vector_dir=args.vector_dir,
        collection_name=args.collection,
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
