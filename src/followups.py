"""Local, knowledge-backed follow-up suggestions; no extra model requests."""

import re

from src.document_titles import BUILTIN_DOCUMENT_TITLES, get_document_display_name

_RETRIEVAL_GUIDE = BUILTIN_DOCUMENT_TITLES["retrieval_quality_guide.md"]
_OPS_GUIDE = BUILTIN_DOCUMENT_TITLES["project_operations_guide.md"]
_RAG_BUILD_GUIDE = BUILTIN_DOCUMENT_TITLES["rag_build_intro.md"]
_AGENTIC_RAG_GUIDE = BUILTIN_DOCUMENT_TITLES["agentic_rag_build_intro.md"]
_RAG_INTRO = BUILTIN_DOCUMENT_TITLES["rag_intro.md"]
_AGENT_INTRO = BUILTIN_DOCUMENT_TITLES["agent_intro.md"]

TOPICS = [
    ("为什么知识库有内容却检索不到？", _RETRIEVAL_GUIDE, ("检索", "找不到", "命中", "知识库")),
    ("RRF 排名融合是什么？", _RETRIEVAL_GUIDE, ("混合", "融合", "排名", "检索")),
    ("Reranker 重排序是什么？", _RETRIEVAL_GUIDE, ("重排序", "质量", "排序", "检索")),
    ("测试覆盖率高是否意味着回答准确率高？", _RETRIEVAL_GUIDE, ("测试", "覆盖率", "准确率", "评估")),
    ("服务重启后哪些数据会保留？", _OPS_GUIDE, ("持久化", "重启", "redis", "历史")),
    ("为什么健康检查成功却无法回答？", _OPS_GUIDE, ("故障", "健康", "启动", "失败")),
    ("已经显示答案但提示历史未确认保存怎么办？", _OPS_GUIDE, ("历史", "保存", "redis", "故障")),
    ("如何验证文档上传已经入库？", _RAG_BUILD_GUIDE, ("上传", "入库", "文档", "流程")),
    ("文档切分过大或过小会有什么影响？", _RAG_BUILD_GUIDE, ("切分", "片段", "chunk", "搭建")),
    ("文档更新后为什么仍然检索到旧内容？", _RAG_BUILD_GUIDE, ("文档", "更新", "索引", "入库")),
    ("混合检索为什么要结合 BM25 和向量检索？", _RAG_BUILD_GUIDE, ("检索", "混合", "bm25", "向量", "embedding")),
    ("如何评估 RAG 的检索结果和回答质量？", _RAG_BUILD_GUIDE, ("rag", "评估", "检索", "回答")),
    ("Agentic RAG 与传统 RAG 有什么区别？", _AGENTIC_RAG_GUIDE, ("agent", "传统", "区别", "工具")),
    ("Tool Schema、Registry 和 Executor 分别负责什么？", _AGENTIC_RAG_GUIDE, ("工具", "schema", "registry", "executor")),
    ("六轮工具调用与六轮会话有什么区别？", _AGENTIC_RAG_GUIDE, ("六轮", "多轮", "循环", "工具", "会话")),
    ("什么情况下应该选择传统 RAG 而不是 Agent？", _AGENTIC_RAG_GUIDE, ("agent", "传统", "选择", "区别")),
    ("如何从传统 RAG 升级到 Agentic RAG？", _AGENTIC_RAG_GUIDE, ("agent", "搭建", "流程", "升级")),
    ("什么是大模型幻觉，RAG 如何缓解幻觉？", _RAG_INTRO, ("幻觉", "编造", "准确", "局限")),
    ("什么是 ReAct，它和本项目执行循环有什么关系？", _AGENT_INTRO, ("react", "循环", "推理", "工具调用")),
    ("什么是 Function Calling（Tool Calling）？", _AGENT_INTRO, ("function", "tool calling", "参数", "schema")),
    ("BM25 是如何计算相关性的？", _RETRIEVAL_GUIDE, ("bm25", "混合", "关键词", "词频")),
    ("SSE 流式输出是怎么工作的？", _OPS_GUIDE, ("流式", "sse", "中断", "推送")),
    ("本项目如何使用 Redis 实现会话隔离、锁和限流？", _OPS_GUIDE, ("redis", "会话", "限流", "409", "429")),
]


def normalize(question):
    return re.sub(r"[\W_]+", "", question.casefold())


def suggest_followups(question, answer, chunks, documents, asked=(), limit=3):
    """Rank maintained topics, then headings from the actual retrieved chunks.

    These are navigation hints, not claims that a model verified the answers.
    Only advertise maintained topics whose source exists in the current library.
    """
    if limit <= 0:
        return []
    uploaded_names = {
        item.get("filename")
        for item in documents
        if item.get("origin") == "上传" and item.get("filename")
    }
    available = {
        get_document_display_name(
            item.get("display_name") or item.get("filename"),
            origin="upload" if item.get("origin") == "上传" else None,
        )
        for item in documents
        if item.get("display_name") or item.get("filename")
    }
    used_sources = {
        get_document_display_name(
            item.get("source"),
            origin="upload" if item.get("source") in uploaded_names else None,
        )
        for item in chunks
        if item.get("source")
    }
    available |= used_sources
    excluded = {normalize(item) for item in [question, *asked]}
    query, context = question.casefold(), answer.casefold()
    candidates = []
    for text, source, keywords in TOPICS:
        if source not in available or normalize(text) in excluded:
            continue
        score = sum(4 for keyword in keywords if keyword in query)
        score += sum(1 for keyword in keywords if keyword in context)
        if score:
            candidates.append((score + (2 if source in used_sources else 0), text))
    for chunk in chunks:
        for heading in re.findall(r"(?m)^##\s+(.+)$", chunk.get("content", "")):
            heading = heading.strip()
            if not heading or len(heading) > 80 or normalize(heading) in normalize(question):
                continue
            text = heading.rstrip("？?") + "？" if heading.startswith(("如何", "什么", "为什么")) else f"请解释「{heading}」。"
            if normalize(text) not in excluded:
                candidates.append((3, text))
    result = []
    for _score, text in sorted(candidates, key=lambda item: -item[0]):
        if normalize(text) not in {normalize(item) for item in result}:
            result.append(text)
        if len(result) >= limit:
            break
    return result
