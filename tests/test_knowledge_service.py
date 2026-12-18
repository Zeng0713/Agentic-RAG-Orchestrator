import uuid

from langchain_core.documents import Document

import src.services.knowledge_service as service_module
from src.services.knowledge_service import KnowledgeService
from src.vector_store import create_vector_store


class FakeVectorStore:
    def __init__(self):
        self.records = {}
        self.fail_next_add = False

    def add_documents(self, documents, ids):
        if self.fail_next_add:
            self.fail_next_add = False
            raise RuntimeError("simulated indexing failure")
        for doc, record_id in zip(documents, ids):
            self.records[record_id] = doc

    def delete(self, ids):
        for record_id in ids:
            self.records.pop(record_id, None)

    def get(self, include=None):
        return {
            "ids": list(self.records),
            "metadatas": [doc.metadata for doc in self.records.values()],
        }


class FakeLLM:
    def __init__(self):
        self.messages = []

    def invoke(self, messages, tools=None, **kwargs):
        self.messages.append(list(messages))
        return type("Response", (), {"content": "基于知识库的回答", "tool_calls": []})()


def make_service(tmp_path, vector_store=None, llm=None):
    return KnowledgeService(
        vector_store=vector_store or FakeVectorStore(),
        llm=llm or FakeLLM(),
        documents_dir=tmp_path / "documents",
        uploads_dir=tmp_path / "uploads",
    )


def test_upload_index_replace_and_restart(tmp_path):
    vector_store = FakeVectorStore()
    service = make_service(tmp_path, vector_store=vector_store)
    max_bytes = 1024 * 1024

    first = service.upload_document("rag.txt", b"RAG first version", max_bytes)
    first_ids = set(vector_store.records)
    assert first["chunk_count"] == 1
    assert service.list_documents()[0]["filename"] == "rag.txt"
    assert service.get_document(first["document_id"])["content"] == "RAG first version"

    updated = service.upload_document(
        "rag.txt",
        b"RAG updated version\n\nSecond paragraph",
        max_bytes,
    )
    assert updated["updated"] is True
    assert first_ids.isdisjoint(vector_store.records)
    assert len(vector_store.records) == updated["chunk_count"]

    restarted = make_service(tmp_path, vector_store=vector_store)
    assert restarted.list_documents()[0]["document_id"] == first["document_id"]
    assert len(restarted.documents) == updated["chunk_count"]
    assert set(vector_store.records) != set()
    assert restarted.get_document(first["document_id"])["content"].startswith("RAG updated")


def test_failed_update_keeps_previous_document_version(tmp_path):
    vector_store = FakeVectorStore()
    service = make_service(tmp_path, vector_store=vector_store)
    first = service.upload_document("stable.md", b"## Original\nold text", 1024)
    previous_ids = set(vector_store.records)
    vector_store.fail_next_add = True

    import pytest
    with pytest.raises(RuntimeError, match="simulated indexing failure"):
        service.upload_document("stable.md", b"## Replacement\nnew text", 1024)

    assert set(vector_store.records) == previous_ids
    assert service.list_documents()[0]["document_id"] == first["document_id"]
    assert len(list((tmp_path / "uploads").glob("*.md"))) == 1


def test_upload_with_builtin_filename_does_not_inflate_builtin_chunk_count(tmp_path):
    folder = tmp_path / "documents"
    folder.mkdir()
    (folder / "rag.md").write_text("## Builtin\nOriginal", encoding="utf-8")
    service = make_service(tmp_path)
    uploaded = service.upload_document("rag.md", b"## Upload A\nA\n## Upload B\nB", 1024)
    listed = service.list_documents()
    builtin = next(item for item in listed if item["origin"] == "内置")
    assert builtin["chunk_count"] == 1
    assert next(item for item in listed if item["origin"] == "上传")["chunk_count"] == 2
    assert service.get_document(uploaded["document_id"])["content"].startswith("## Upload A")


def test_session_histories_are_isolated(tmp_path):
    llm = FakeLLM()
    service = make_service(tmp_path, llm=llm)
    session_a, session_b = str(uuid.uuid4()), str(uuid.uuid4())

    service.chat(session_a, "A 的第一轮")
    service.chat(session_b, "B 的独立对话")
    service.chat(session_a, "A 的追问")

    third_request = llm.messages[2]
    assert any(message.get("content") == "A 的第一轮" for message in third_request)
    assert not any(message.get("content") == "B 的独立对话" for message in third_request)

    service.clear_session(session_a)
    service.chat(session_a, "清空后的新问题")
    fourth_request = llm.messages[3]
    assert not any(message.get("content") == "A 的第一轮" for message in fourth_request)


def test_rag_mode_streams_answer_and_returns_only_cited_sources(tmp_path, monkeypatch):
    source_doc = Document(
        page_content="## RAG\nRAG 内容",
        metadata={"source": r"C:\\knowledge\\rag_intro.md"},
    )
    monkeypatch.setattr(service_module, "retrieve_documents", lambda *_args: [source_doc])

    def fake_generate_answer(_question, _docs, _llm, on_token=None, history=None):
        if on_token:
            on_token("RAG 是检索增强生成 [资料 1]。")
        return "RAG 是检索增强生成 [资料 1]。"

    monkeypatch.setattr(service_module, "generate_answer", fake_generate_answer)
    service = make_service(tmp_path)
    streamed = []

    result = service.chat(
        str(uuid.uuid4()),
        "什么是 RAG？",
        mode="rag",
        on_token=streamed.append,
    )

    assert result["mode"] == "rag"
    assert result["sources"] == ["RAG 基础入门"]
    assert result["retrieved_chunks"] == [{
        "source": "RAG 基础入门",
        "content": "## RAG\nRAG 内容",
    }]
    assert result["tool_events"] == []
    assert streamed == ["RAG 是检索增强生成 [资料 1]。"]


def test_chroma_data_persists_after_reopening(tmp_path):
    class FakeEmbeddings:
        def embed_documents(self, texts):
            return [[float(len(text)), 1.0, 0.0] for text in texts]

        def embed_query(self, text):
            return [float(len(text)), 1.0, 0.0]

    path = tmp_path / "persistent-chroma"
    store = create_vector_store(FakeEmbeddings(), db_path=path)
    store.add_documents(
        [Document(page_content="persistent content", metadata={"source": "memory.md"})],
        ids=["persistent_0"],
    )

    reopened = create_vector_store(FakeEmbeddings(), db_path=path)

    assert reopened.get()["ids"] == ["persistent_0"]


def test_upload_precomputes_vectors_and_chroma_retrieval_uses_them(tmp_path):
    class LocalEmbeddings:
        def __init__(self):
            self.writes = 0

        def embed_documents(self, texts):
            self.writes += 1
            return [[float(len(text)), 1.0, 0.0] for text in texts]

        def embed_query(self, text):
            return [float(len(text)), 1.0, 0.0]

    embeddings = LocalEmbeddings()
    store = create_vector_store(embeddings, db_path=tmp_path / "db")
    service = make_service(tmp_path, vector_store=store)
    service.upload_document("rag.md", b"## RAG\nretrieval content", 1024)
    assert embeddings.writes == 1, "Publishing precomputed vectors must not call embedding twice"
    result = service._retriever.retrieve("RAG")
    assert result[0].page_content == "## RAG\nretrieval content"


def test_upload_refreshes_bm25_index_for_hybrid_retrieval(tmp_path):
    class StaticEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, _text):
            return [1.0, 0.0, 0.0]

    store = create_vector_store(StaticEmbeddings(), db_path=tmp_path / "bm25-db")
    service = make_service(tmp_path, vector_store=store)
    service.upload_document("ops.md", b"## Guide\n\nLegacy code OLD-9901", 1024)
    service.upload_document("other.md", b"## Other\n\nUnrelated text", 1024)

    first_hits = service._retriever.retrieve("OLD-9901", max_results=1)
    assert "OLD-9901" in first_hits[0].page_content

    service.upload_document("ops.md", b"## Guide\n\nUpdated code NEW-7788", 1024)
    updated_hits = service._retriever.retrieve("NEW-7788", max_results=1)
    assert "NEW-7788" in updated_hits[0].page_content
    assert service._bm25_index.search("OLD-9901", k=4) == []


def test_builtin_documents_expose_chinese_display_names_across_list_preview_and_agent_chat(tmp_path):
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    (docs_dir / "rag_build_intro.md").write_text("## 混合检索\nBM25 与向量融合。", encoding="utf-8")

    class ToolCallingLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, _messages, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                return type("Response", (), {
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "name": "knowledge_search",
                        "args": {"question": "混合检索"},
                    }],
                })()
            return type("Response", (), {
                "content": "依据《RAG 搭建指南》，混合检索结合 BM25 与向量检索。",
                "tool_calls": [],
            })()

    class EmptyVectorStore:
        def similarity_search_with_score(self, _question, k):
            return []

    service = KnowledgeService(
        vector_store=EmptyVectorStore(),
        llm=ToolCallingLLM(),
        documents_dir=docs_dir,
        uploads_dir=tmp_path / "uploads",
    )
    listed = service.list_documents()
    assert listed[0]["display_name"] == "RAG 搭建指南"
    preview = service.get_document(listed[0]["document_id"])
    assert preview["display_name"] == "RAG 搭建指南"

    tool_events = []
    chat_result = service.chat(
        str(uuid.uuid4()),
        "什么是混合检索？",
        mode="agent",
        on_tool_event=tool_events.append,
    )
    assert chat_result["sources"] == ["RAG 搭建指南"]
    assert chat_result["retrieved_chunks"][0]["source"] == "RAG 搭建指南"
    assert tool_events[0]["result"][0]["source"] == "RAG 搭建指南"
    assert "rag_build_intro.md" not in str(chat_result["sources"])

