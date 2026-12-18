from langchain_core.documents import Document

import src.tools as tools


def test_knowledge_search(monkeypatch):
    fake_docs = [
        Document(
            page_content=(
                "## 什么是 RAG\n\n"
                "RAG 是检索增强生成。"
            ),
            metadata={
                "source": "rag_intro.md"
            },
        )
    ]

    def fake_retrieve_documents(
        question,
        documents,
        vector_store,
    ):
        return fake_docs

    monkeypatch.setattr(
        tools,
        "retrieve_documents",
        fake_retrieve_documents,
    )

    results = tools.knowledge_search(
        question="什么是 RAG？",
        documents=[],
        vector_store=None,
    )

    assert len(results) == 1

    assert (
        results[0]["content"]
        == fake_docs[0].page_content
    )

    assert (
        results[0]["source"]
        == "RAG 基础入门"
    )

def test_list_knowledge_sources():
    documents = [
        Document(
            page_content="Agent 内容 1",
            metadata={
                "source": "agent_intro.md"
            },
        ),
        Document(
            page_content="Agent 内容 2",
            metadata={
                "source": "agent_intro.md"
            },
        ),
        Document(
            page_content="RAG 内容",
            metadata={
                "source": "rag_intro.md"
            },
        ),
    ]

    sources = tools.list_knowledge_sources(
        documents
    )

    assert sources == [
        "Agent 与核心概念",
        "RAG 基础入门",
    ]


def test_tools_hide_server_paths_from_sources():
    document = Document(
        page_content="知识内容",
        metadata={"source": r"C:\\server\\data\\private.md"},
    )

    assert tools.list_knowledge_sources([document]) == ["private.md"]


def test_tools_preserve_uploaded_filename_even_when_colliding_with_builtin():
    builtin = Document(
        page_content="内置内容",
        metadata={"source": "data/documents/rag_intro.md", "origin": "builtin"},
    )
    uploaded = Document(
        page_content="上传内容",
        metadata={"source": "rag_intro.md", "origin": "upload", "document_id": "u1"},
    )

    assert tools.list_knowledge_sources([builtin, uploaded]) == [
        "RAG 基础入门",
        "rag_intro.md",
    ]
