import pytest
from langchain_core.documents import Document

from src.retriever import (
    BM25Index,
    reciprocal_rank_fusion,
    retrieve_documents,
    tokenize,
)


class FakeVectorStore:
    """
    模拟向量数据库，
    避免测试时调用真实 Embedding API。
    """

    def __init__(self, results):
        self.results = results

    def similarity_search_with_score(
        self,
        question,
        k=4,
    ):
        return self.results[:k]


@pytest.mark.parametrize(
    "question, expected_title",
    [
        (
            "什么是 Agent？",
            "## 什么是 Agent",
        ),
        (
            "什么是 RAG？",
            "## 什么是 RAG",
        ),
        (
            "向量数据库有什么作用？",
            "## 什么是向量数据库",
        ),
        (
            "Agent 的执行循环有什么作用？",
            "## Agent 的执行循环",
        ),
    ],
)
def test_title_match_retrieval(
    question,
    expected_title,
):
    # Arrange
    documents = [
        Document(
            page_content=(
                "## 什么是 Agent\n\n"
                "Agent 是能够执行任务的系统。"
            )
        ),
        Document(
            page_content=(
                "## 什么是 RAG\n\n"
                "RAG 是检索增强生成。"
            )
        ),
        Document(
            page_content=(
                "## 什么是向量数据库\n\n"
                "向量数据库用于存储和检索向量。"
            )
        ),
        Document(
            page_content=(
                "## Agent 的执行循环\n\n"
                "执行循环负责协调模型和工具。"
            )
        ),
    ]

    # 故意让向量检索结果不可靠
    vector_results = [
        (
            documents[0],
            0.8,
        )
    ]

    fake_vector_store = FakeVectorStore(
        vector_results
    )

    # Act
    results = retrieve_documents(
        question=question,
        documents=documents,
        vector_store=fake_vector_store,
    )

    # Assert
    first_title = (
        results[0]
        .page_content
        .splitlines()[0]
    )

    assert first_title == expected_title


def test_tokenize_handles_mixed_chinese_and_english():
    tokens = tokenize("如何使用 BGE-M3 排查错误码 ERR-4091？")

    assert "bge-m3" in tokens
    assert "bge" in tokens
    assert "m3" in tokens
    assert "err-4091" in tokens
    assert "4091" in tokens
    assert "排查" in tokens
    assert "错误" in tokens
    assert "的" not in tokens
    assert tokenize("") == []


def test_bm25_ranks_exact_body_keyword_without_title_match():
    documents = [
        Document(
            page_content="## 常见故障排查\n\n网络超时请检查代理配置和重试参数。"
        ),
        Document(
            page_content="## 运维手册\n\n出现错误码 ERR-4091 时，表示会话锁冲突，需等待前序请求完成。"
        ),
        Document(
            page_content="## 部署说明\n\n服务默认监听 8000 端口。"
        ),
    ]

    index = BM25Index(documents)
    results = index.search("报错 ERR-4091 怎么办？", k=3)

    assert len(results) >= 1
    assert "ERR-4091" in results[0][0].page_content
    assert results[0][1] > 0
    assert all("8000 端口" not in doc.page_content for doc, _ in results)


def test_bm25_idf_stays_positive_on_small_corpus():
    documents = [
        Document(page_content="RAG 检索增强生成介绍。"),
        Document(page_content="RAG 在企业知识库中的落地实践，多次强调 RAG 检索质量。"),
    ]

    index = BM25Index(documents)
    results = index.search("RAG", k=2)

    assert len(results) == 2
    assert results[0][1] > 0
    assert results[1][1] > 0
    assert "多次强调 RAG" in results[0][0].page_content


def test_hybrid_rrf_boosts_document_recalled_by_both_bm25_and_vector():
    doc_a = Document(page_content="## 概览\n\n通用系统架构与组件介绍。")
    doc_b = Document(page_content="## 接口规范\n\n限流使用 60 秒滑动窗口并返回 429 Retry-After。")
    doc_c = Document(page_content="## 日志策略\n\n按天轮转并保留七天。")
    documents = [doc_a, doc_b, doc_c]

    # 向量检索把 doc_a 排第 1、doc_b 排第 2；但 BM25 精准命中 429 和 Retry-After 把 doc_b 排第 1
    vector_store = FakeVectorStore([(doc_a, 0.9), (doc_b, 0.85)])

    results = retrieve_documents(
        question="触发 429 Retry-After 限流规则是什么？",
        documents=documents,
        vector_store=vector_store,
        k=4,
        max_results=2,
    )

    assert len(results) == 2
    assert results[0] == doc_b
    assert results[1] == doc_a


def test_hybrid_retrieval_falls_back_to_vector_for_semantic_paraphrase():
    doc_semantic = Document(page_content="## 质量保障\n\n降低模型编造事实的概率需要引入引用约束。")
    doc_other = Document(page_content="## 启动方式\n\n双击桌面图标启动服务。")
    documents = [doc_semantic, doc_other]

    # 提问与正文完全无字面重合，BM25 召回为空，应完整保留向量语义排序
    vector_store = FakeVectorStore([(doc_semantic, 0.92), (doc_other, 0.2)])

    results = retrieve_documents(
        question="怎么减少胡说八道？",
        documents=documents,
        vector_store=vector_store,
        k=4,
        max_results=2,
    )

    assert results == [doc_semantic, doc_other]


def test_rrf_deduplicates_and_respects_max_results():
    doc_1 = Document(page_content="片段 1")
    doc_2 = Document(page_content="片段 2")
    doc_3 = Document(page_content="片段 3")

    fused = reciprocal_rank_fusion(
        [[doc_1, doc_1, doc_2], [doc_2, doc_3, doc_1]],
        rrf_k=60,
        max_results=2,
    )

    assert len(fused) == 2
    assert len({doc.page_content for doc in fused}) == 2
    assert set(doc.page_content for doc in fused) == {"片段 1", "片段 2"}


def test_bm25_empty_corpus_or_empty_query():
    assert BM25Index([]).search("RAG", k=4) == []
    index = BM25Index([Document(page_content="## RAG\n\n内容")])
    assert index.search("", k=4) == []
    assert index.search("RAG", k=0) == []
