"""RAG support for skating coach feedback.

The module prefers a persistent Chroma vector index and falls back to local
TF-IDF when Chroma is unavailable, the index is missing, or retrieval fails.
Retrieved chunks are optionally passed to an OpenAI-compatible chat completion
endpoint. If no LLM is configured or the request fails, callers can fall back
to the existing rule-based feedback.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"
DEFAULT_VECTOR_DIR = PROJECT_ROOT / "vector_store" / "chroma"
DEFAULT_COLLECTION = "skating_coach"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass(frozen=True)
class KnowledgeChunk:
    source: str
    section: str
    text: str
    score: float = 0.0
    action: str = ""
    retriever: str = "tfidf"

    @property
    def title(self) -> str:
        return self.section

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "section": self.section,
            "title": self.section,
            "text": self.text,
            "score": round(float(self.score), 4),
            "retriever": self.retriever,
        }


class RagKnowledgeBase:
    def __init__(self, knowledge_dir: str | Path = DEFAULT_KNOWLEDGE_BASE_DIR) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.chunks = load_knowledge_chunks(self.knowledge_dir)
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix = None
        if self.chunks:
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            self.matrix = self.vectorizer.fit_transform(
                [f"{chunk.source}\n{chunk.section}\n{chunk.action}\n{chunk.text}" for chunk in self.chunks]
            )

    def search(self, query: str, top_k: int = 3) -> List[KnowledgeChunk]:
        if not query.strip() or not self.chunks or self.vectorizer is None or self.matrix is None:
            return []
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).ravel()
        ranked = scores.argsort()[::-1][:max(1, top_k)]
        results: List[KnowledgeChunk] = []
        for index in ranked:
            score = float(scores[index])
            if score <= 0.0:
                continue
            chunk = self.chunks[int(index)]
            results.append(KnowledgeChunk(chunk.source, chunk.section, chunk.text, score, chunk.action, "tfidf"))
        return results


class ChromaKnowledgeBase:
    def __init__(
        self,
        vector_dir: str | Path = DEFAULT_VECTOR_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        embedding_provider: str = "local",
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.vector_dir = Path(vector_dir)
        self.collection_name = collection_name
        self.embedding_provider = embedding_provider
        self.embedding_model = embedding_model
        self.collection = _create_chroma_collection(
            self.vector_dir,
            self.collection_name,
            self.embedding_provider,
            self.embedding_model,
        )
        count = self.collection.count()
        if count <= 0:
            raise ValueError(f"Chroma collection is empty: {self.collection_name}")

    def search(self, query: str, top_k: int = 3) -> List[KnowledgeChunk]:
        if not query.strip():
            return []
        payload = self.collection.query(
            query_texts=[query],
            n_results=max(1, top_k),
            include=["documents", "metadatas", "distances"],
        )
        documents = (payload.get("documents") or [[]])[0]
        metadatas = (payload.get("metadatas") or [[]])[0]
        distances = (payload.get("distances") or [[]])[0]
        results: List[KnowledgeChunk] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            metadata = metadata or {}
            score = _distance_to_score(distance)
            results.append(
                KnowledgeChunk(
                    source=str(metadata.get("source", "")),
                    section=str(metadata.get("section", "")),
                    text=str(document),
                    score=score,
                    action=str(metadata.get("action", "")),
                    retriever="chroma",
                )
            )
        return results


_DEFAULT_KB: Optional[RagKnowledgeBase] = None
_DEFAULT_CHROMA_KB: Optional[ChromaKnowledgeBase] = None


def get_default_knowledge_base() -> RagKnowledgeBase:
    global _DEFAULT_KB
    if _DEFAULT_KB is None:
        kb_dir = os.getenv("DEEP_RAG_KNOWLEDGE_DIR", str(DEFAULT_KNOWLEDGE_BASE_DIR))
        _DEFAULT_KB = RagKnowledgeBase(kb_dir)
    return _DEFAULT_KB


def get_default_chroma_knowledge_base() -> ChromaKnowledgeBase:
    global _DEFAULT_CHROMA_KB
    if _DEFAULT_CHROMA_KB is None:
        _DEFAULT_CHROMA_KB = ChromaKnowledgeBase(
            vector_dir=os.getenv("DEEP_RAG_VECTOR_DIR", str(DEFAULT_VECTOR_DIR)),
            collection_name=os.getenv("DEEP_RAG_COLLECTION", DEFAULT_COLLECTION),
            embedding_provider=os.getenv("DEEP_RAG_EMBEDDING_PROVIDER", "local"),
            embedding_model=os.getenv("DEEP_RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        )
    return _DEFAULT_CHROMA_KB


def load_knowledge_chunks(knowledge_dir: str | Path) -> List[KnowledgeChunk]:
    root = Path(knowledge_dir)
    if not root.exists():
        return []
    chunks: List[KnowledgeChunk] = []
    for path in sorted(root.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        chunks.extend(_split_markdown(path, text))
    return chunks


def _split_markdown(path: Path, text: str) -> List[KnowledgeChunk]:
    chunks: List[KnowledgeChunk] = []
    current_section = path.stem
    current_lines: List[str] = []
    action = path.stem

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            for paragraph in _split_paragraphs(body):
                chunks.append(KnowledgeChunk(path.name, current_section, paragraph, action=action))

    for line in text.splitlines():
        heading = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
        if heading:
            flush()
            current_section = heading.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)
    flush()
    return chunks


def _split_paragraphs(text: str) -> List[str]:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    paragraphs: List[str] = []
    for block in blocks:
        if len(block) <= 700:
            paragraphs.append(block)
            continue
        sentences = re.split(r"(?<=[。！？!?])\s*", block)
        buf = ""
        for sentence in sentences:
            if not sentence:
                continue
            if len(buf) + len(sentence) > 700 and buf:
                paragraphs.append(buf.strip())
                buf = sentence
            else:
                buf += sentence
        if buf.strip():
            paragraphs.append(buf.strip())
    return paragraphs


def build_feedback_query(prediction: Dict[str, Any]) -> str:
    action_label = _extract_action_label(prediction)
    quality_score = prediction.get("quality_score")
    quality_level = prediction.get("quality_level") or prediction.get("quality_label")
    confidence = _extract_confidence(prediction)
    return (
        f"轮滑 动作 {action_label} 质量分 {quality_score} 等级 {quality_level} "
        f"置信度 {confidence} 常见错误 纠正建议 训练方法"
    )


def retrieve_knowledge(prediction: Dict[str, Any], top_k: Optional[int] = None) -> List[Dict[str, Any]]:
    resolved_top_k = top_k if top_k is not None else int(os.getenv("DEEP_RAG_TOP_K", "3"))
    query = build_feedback_query(prediction)
    retriever = os.getenv("DEEP_RAG_RETRIEVER", "chroma").lower()
    if retriever == "chroma":
        try:
            chroma_kb = get_default_chroma_knowledge_base()
            results = chroma_kb.search(query, top_k=resolved_top_k)
            if results:
                return [chunk.to_dict() for chunk in results]
        except Exception:
            pass
    kb = get_default_knowledge_base()
    return [chunk.to_dict() for chunk in kb.search(query, top_k=resolved_top_k)]


def build_llm_context(retrieved: List[Dict[str, Any]]) -> str:
    if not retrieved:
        return "未检索到可用知识片段。"
    lines: List[str] = []
    for index, item in enumerate(retrieved, start=1):
        lines.append(
            f"[{index}] 来源: {item.get('source')} / 章节: {item.get('section', item.get('title'))}\n"
            f"{item.get('text')}"
        )
    return "\n\n".join(lines)


def build_rag_prompt(prediction: Dict[str, Any], rule_feedback: Dict[str, Any], context: str) -> List[Dict[str, str]]:
    payload = {
        "action_label": _extract_action_label(prediction),
        "quality_score": prediction.get("quality_score"),
        "quality_level": prediction.get("quality_level") or prediction.get("quality_label"),
        "confidence": _extract_confidence(prediction),
        "reference_similarity_score": prediction.get("reference_similarity_score"),
        "rule_feedback": rule_feedback,
    }
    system = (
        "你是一名专业轮滑与花样滑冰基础训练教练。你必须基于传感器评分、规则反馈和检索知识库，"
        "给出安全、具体、可执行的中文训练反馈。不要编造没有依据的动作细节。"
    )
    user = f"""
请根据输入生成结构化反馈。输出必须是 JSON 对象，字段固定为：
{{
  "score_card": {{"overall": 数字, "completeness": 数字, "duration_ok": 布尔值, "similarity": 数字}},
  "label": "优秀/良好/一般/不合格/未知",
  "summary": "一句中文总结",
  "positives": ["优点1"],
  "issues": ["问题1"],
  "advice": ["建议1", "建议2"]
}}

Few-shot 示例 1：
输入：action_label=weight_shift, quality_score=82, quality_level=良好, confidence=0.91
输出：{{"score_card": {{"overall": 82.0, "completeness": 98, "duration_ok": true, "similarity": 85}}, "label": "良好", "summary": "整体评分 82.0 分，重心转移结构正确，但细节仍需打磨。", "positives": ["支撑转换较清晰"], "issues": ["重心转移平滑度仍有提升空间"], "advice": ["放慢节奏，每次转移后保持单脚支撑 1 秒", "检查膝盖是否对准脚尖，避免内扣"]}}

Few-shot 示例 2：
输入：action_label=balance, quality_score=55, quality_level=不合格, confidence=0.68
输出：{{"score_card": {{"overall": 55.0, "completeness": 95, "duration_ok": false, "similarity": 40}}, "label": "不合格", "summary": "整体评分 55.0 分，平衡控制不足，需要回到低速基础练习。", "positives": [], "issues": ["支撑稳定性不足", "可能存在上半身代偿"], "advice": ["先做单脚站立和低速直线滑行", "减少摆臂幅度，用核心保持身体稳定"]}}

检索知识库：
{context}

本次输入：
{json.dumps(payload, ensure_ascii=False)}
""".strip()
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def generate_rag_feedback(
    prediction: Dict[str, Any],
    rule_feedback_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    top_k: int = 3,
) -> Dict[str, Any]:
    rule_feedback = rule_feedback_fn(prediction)
    retrieved = retrieve_knowledge(prediction, top_k=top_k)
    context = build_llm_context(retrieved)
    feedback = dict(rule_feedback)
    feedback["rag_used"] = False
    feedback["retrieved_knowledge"] = retrieved

    if not _llm_enabled():
        return feedback

    try:
        messages = build_rag_prompt(prediction, rule_feedback, context)
        llm_feedback = _call_llm(messages)
        if not isinstance(llm_feedback, dict):
            return feedback
        merged = dict(rule_feedback)
        merged.update({key: llm_feedback.get(key, rule_feedback.get(key)) for key in rule_feedback.keys()})
        merged["rag_used"] = True
        merged["retrieved_knowledge"] = retrieved
        return merged
    except Exception:
        return feedback


def _llm_enabled() -> bool:
    return os.getenv("DEEP_RAG_LLM_ENABLED", "false").lower() == "true" and bool(os.getenv("DEEP_RAG_LLM_API_KEY"))


def _create_chroma_collection(
    vector_dir: str | Path,
    collection_name: str,
    embedding_provider: str,
    embedding_model: str,
) -> Any:
    import chromadb
    from chromadb.utils import embedding_functions

    if embedding_provider != "local":
        raise ValueError(f"Unsupported embedding provider: {embedding_provider}")
    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)
    client = chromadb.PersistentClient(path=str(vector_dir))
    return client.get_collection(name=collection_name, embedding_function=embedding_function)


def _distance_to_score(distance: Any) -> float:
    try:
        value = float(distance)
    except (TypeError, ValueError):
        return 0.0
    return 1.0 / (1.0 + max(value, 0.0))


def _call_llm(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    base_url = os.getenv("DEEP_RAG_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("DEEP_RAG_LLM_MODEL", "gpt-4o-mini")
    api_key = os.getenv("DEEP_RAG_LLM_API_KEY", "")
    timeout = float(os.getenv("DEEP_RAG_LLM_TIMEOUT_SECONDS", "20"))
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM request failed: {exc}") from exc
    content = body["choices"][0]["message"]["content"]
    return json.loads(content)


def _extract_action_label(prediction: Dict[str, Any]) -> str:
    if prediction.get("action_label"):
        return str(prediction["action_label"])
    pred = prediction.get("prediction")
    if isinstance(pred, dict) and pred.get("label_name"):
        return str(pred["label_name"])
    return "unknown"


def _extract_confidence(prediction: Dict[str, Any]) -> Any:
    if prediction.get("confidence") is not None:
        return prediction.get("confidence")
    pred = prediction.get("prediction")
    if isinstance(pred, dict):
        return pred.get("confidence")
    return None
