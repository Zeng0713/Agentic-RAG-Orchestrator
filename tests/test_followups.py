from pathlib import Path

from src.document_loader import load_documents
from src.followups import TOPICS, suggest_followups
from src.tools import knowledge_search


def test_followups_require_available_sources_and_exclude_asked_questions():
    docs = [{"filename": "rag_build_intro.md"}]
    asked = ["如何验证文档上传已经入库？"]
    result = suggest_followups("RAG 文档上传流程", "文档切分后入库", [], docs, asked)
    assert result and len(result) <= 3
    assert asked[0] not in result
    assert all("Agent" not in item for item in result)
    assert suggest_followups("RAG", "RAG", [], []) == []


def test_custom_document_headings_can_supply_followups():
    chunks = [{"source": "team.md", "content": "## 如何配置开发环境\n配置说明"}]
    assert suggest_followups("团队开发规范", "说明", chunks, [{"filename": "team.md"}]) == ["如何配置开发环境？"]


def test_agent_followups_are_related_and_do_not_repeat_current_question():
    question = "Agentic RAG 与传统 RAG 有什么区别？"
    result = suggest_followups(question, "Agent 使用工具调用", [], [{"filename": "agentic_rag_build_intro.md"}])
    assert question not in result
    assert "什么情况下应该选择传统 RAG 而不是 Agent？" in result


def test_homepage_questions_three_and_four_have_direct_searchable_evidence():
    documents = load_documents(Path(__file__).parents[1] / "data/documents")

    class EmptyVectorStore:
        def similarity_search_with_score(self, _question, k):
            return []

    for question, display_name, expected in [
        ("从文档上传到向量入库，RAG 搭建要经过哪些步骤？", "RAG 搭建指南", "BGE-M3"),
        ("Agentic RAG 与传统 RAG 有什么区别？", "Agentic RAG 编排", "流程控制"),
    ]:
        result = knowledge_search(question, documents, EmptyVectorStore())
        assert result[0]["source"] == display_name
        assert expected in result[0]["content"]
        # The overview must survive the Agent's current 1,800-byte snippet budget.
        assert len(result[0]["content"].encode("utf-8")) <= 1800


def test_expanded_library_exposes_direct_answers_without_claiming_missing_features():
    documents = load_documents(Path(__file__).parents[1] / "data/documents")

    class EmptyVectorStore:
        def similarity_search_with_score(self, _question, k):
            return []

    for question, display_name, expected in [
        ("RRF 排名融合是什么？", "检索质量与评估", "RRF 合并 BM25、向量检索与标题匹配结果"),
        ("Reranker 重排序是什么？", "检索质量与评估", "没有接入 Reranker"),
        ("测试覆盖率高是否意味着回答准确率高？", "检索质量与评估", "不是"),
        ("当前项目可以直接多机器部署吗？", "项目使用与排障", "本地知识库单点"),
        ("已经显示答案但提示历史未确认保存怎么办？", "项目使用与排障", "unconfirmed"),
    ]:
        result = knowledge_search(question, documents, EmptyVectorStore())
        assert result[0]["source"] == display_name
        assert expected in result[0]["content"]
        assert len(result[0]["content"].encode("utf-8")) <= 1800


def test_all_workbench_questions_have_direct_evidence_within_budget():
    documents = load_documents(Path(__file__).parents[1] / "data/documents")
    assert all(len(doc.page_content.encode("utf-8")) <= 1800 for doc in documents)

    class EmptyVectorStore:
        def similarity_search_with_score(self, _question, k):
            return []

    home_questions = [
        ("RAG 是什么？它的基本流程有哪些？", "RAG 基础入门"),
        ("混合检索是什么？关键词检索和向量检索如何互补？", "RAG 搭建指南"),
        ("从文档上传到向量入库，RAG 搭建要经过哪些步骤？", "RAG 搭建指南"),
        ("Agentic RAG 与传统 RAG 有什么区别？", "Agentic RAG 编排"),
    ]
    all_checks = home_questions + [(text, source) for text, source, _kw in TOPICS]

    for question, expected_source in all_checks:
        results = knowledge_search(question, documents, EmptyVectorStore())
        assert results, f"未召回任何结果：{question}"
        assert any(item["source"] == expected_source for item in results), (
            f"问题未命中预期文档 {expected_source}：{question} -> {[item['source'] for item in results]}"
        )
        assert all(len(item["content"].encode("utf-8")) <= 1800 for item in results)


def test_followups_accept_chinese_display_names_from_documents_and_chunks():
    docs = [{"filename": "retrieval_quality_guide.md", "display_name": "检索质量与评估", "origin": "内置"}]
    chunks = [{"source": "检索质量与评估", "content": "## RRF 排名融合是什么\nRRF 融合说明"}]
    result = suggest_followups("混合检索效果怎么样？", "可以通过 RRF 融合改进排序。", chunks, docs)
    assert "RRF 排名融合是什么？" in result

