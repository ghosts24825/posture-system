"""Tests for lightweight RAG coach feedback."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import build_rag_index
from src import rag_feedback
from src.rag_feedback import RagKnowledgeBase, build_feedback_query, generate_rag_feedback, retrieve_knowledge


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _prediction() -> Dict[str, Any]:
    return {
        "action_label": "weight_shift",
        "quality_score": 72.0,
        "quality_level": "一般",
        "confidence": 0.82,
        "missing_ratio": 0.03,
    }


def _rule_feedback(_prediction: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "score_card": {"overall": 72.0, "completeness": 97, "duration_ok": True, "similarity": 0},
        "label": "一般",
        "summary": "规则反馈摘要",
        "positives": ["数据完整"],
        "issues": ["稳定性不足"],
        "advice": ["降低速度练习重心控制"],
    }


def test_knowledge_base_loads_markdown_chunks() -> None:
    kb = RagKnowledgeBase(PROJECT_ROOT / "knowledge_base")

    assert len(kb.chunks) >= 4
    sources = {chunk.source for chunk in kb.chunks}
    assert "weight_shift.md" in sources
    assert "balance.md" in sources
    assert "edge_control.md" in sources
    assert "common_errors.md" in sources


def test_weight_shift_query_retrieves_related_chunk() -> None:
    kb = RagKnowledgeBase(PROJECT_ROOT / "knowledge_base")
    results = kb.search(build_feedback_query(_prediction()), top_k=3)

    assert results
    assert any("weight_shift.md" == item.source for item in results)
    assert any("重心" in item.text or "Weight Shift" in item.title for item in results)


def test_chroma_index_builds_with_chunk_metadata(monkeypatch, tmp_path) -> None:
    added = {}

    class FakeCollection:
        def add(self, ids, documents, metadatas):
            added["ids"] = ids
            added["documents"] = documents
            added["metadatas"] = metadatas

    class FakeClient:
        def delete_collection(self, _name):
            return None

        def create_collection(self, name, embedding_function, metadata):
            added["collection_name"] = name
            added["embedding_function"] = embedding_function
            added["collection_metadata"] = metadata
            return FakeCollection()

    monkeypatch.setattr(build_rag_index, "_create_chroma_client", lambda _vector_dir: FakeClient())
    monkeypatch.setattr(build_rag_index, "_create_embedding_function", lambda _provider, _model: "fake-embedding")

    result = build_rag_index.build_chroma_index(
        knowledge_dir=PROJECT_ROOT / "knowledge_base",
        vector_dir=tmp_path / "chroma",
        collection_name="test_collection",
    )

    assert result["chunks"] >= 4
    assert added["collection_name"] == "test_collection"
    assert len(added["ids"]) == len(added["documents"]) == len(added["metadatas"])
    assert {"source", "section", "action"}.issubset(set(added["metadatas"][0].keys()))


def test_chroma_weight_shift_retrieval_returns_expected_schema(monkeypatch, tmp_path) -> None:
    class FakeCollection:
        def count(self):
            return 1

        def query(self, query_texts, n_results, include):
            assert "weight_shift" in query_texts[0]
            return {
                "documents": [["重心转移要求身体重心平稳移动到支撑脚。"]],
                "metadatas": [[{"source": "weight_shift.md", "section": "动作要点", "action": "weight_shift"}]],
                "distances": [[0.2]],
            }

    monkeypatch.setenv("DEEP_RAG_RETRIEVER", "chroma")
    monkeypatch.setenv("DEEP_RAG_VECTOR_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(rag_feedback, "_DEFAULT_CHROMA_KB", None)
    monkeypatch.setattr(rag_feedback, "_create_chroma_collection", lambda *_args: FakeCollection())

    results = retrieve_knowledge(_prediction(), top_k=1)

    assert results
    assert results[0]["source"] == "weight_shift.md"
    assert results[0]["section"] == "动作要点"
    assert results[0]["retriever"] == "chroma"
    assert results[0]["score"] > 0


def test_rag_falls_back_to_rule_feedback_when_llm_unavailable(monkeypatch) -> None:
    monkeypatch.setenv("DEEP_RAG_LLM_ENABLED", "false")
    os.environ.pop("DEEP_RAG_LLM_API_KEY", None)

    result = generate_rag_feedback(_prediction(), _rule_feedback, top_k=2)

    assert result["rag_used"] is False
    assert result["summary"] == "规则反馈摘要"
    assert result["retrieved_knowledge"]


def test_chroma_unavailable_falls_back_to_tfidf(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("DEEP_RAG_RETRIEVER", "chroma")
    monkeypatch.setenv("DEEP_RAG_VECTOR_DIR", str(tmp_path / "missing-chroma"))
    monkeypatch.setattr(rag_feedback, "_DEFAULT_CHROMA_KB", None)
    monkeypatch.setattr(rag_feedback, "_DEFAULT_KB", None)
    monkeypatch.setattr(rag_feedback, "_create_chroma_collection", lambda *_args: (_ for _ in ()).throw(RuntimeError("no chroma")))

    results = retrieve_knowledge(_prediction(), top_k=2)

    assert results
    assert all(item["retriever"] == "tfidf" for item in results)
