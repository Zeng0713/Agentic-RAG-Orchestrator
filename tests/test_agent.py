import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessageChunk

import src.agent as agent


class FakeResponse:
    def __init__(
        self,
        content="",
        tool_calls=None,
    ):
        self.content = content
        self.tool_calls = tool_calls or []


class FakeLLM:
    def __init__(self, responses):
        self.responses = responses
        self.index = 0
        self.messages = []

    def invoke(self, messages, tools=None):
        self.messages.append(list(messages))
        response = self.responses[self.index]
        self.index += 1
        return response


def test_run_agent_without_tool():
    llm = FakeLLM(
        [
            FakeResponse(
                content="你好！",
            )
        ]
    )

    result = agent.run_agent(
        question="你好",
        llm=llm,
        documents=[],
        vector_store=None,
    )

    assert result == "你好！"


def test_run_agent_includes_previous_turns():
    llm = FakeLLM([FakeResponse(content="RAG 是检索增强生成。")])
    history = [
        {"role": "user", "content": "什么是 RAG？"},
        {"role": "assistant", "content": "RAG 是检索增强生成。"},
    ]

    agent.run_agent(
        question="它有哪些搭建步骤？",
        llm=llm,
        documents=[],
        vector_store=None,
        history=history,
    )

    sent_messages = llm.messages[0]
    assert sent_messages[-3:] == history + [
        {"role": "user", "content": "它有哪些搭建步骤？"}
    ]


def test_add_conversation_turn_keeps_only_six_turns():
    history = []
    for index in range(7):
        agent.add_conversation_turn(history, f"问题{index}", f"回答{index}")

    assert len(history) == 12
    assert history[0] == {"role": "user", "content": "问题1"}
    assert history[-1] == {"role": "assistant", "content": "回答6"}


def test_run_agent_with_tool(monkeypatch):
    first_response = FakeResponse(
        tool_calls=[
            {
                "id": "call_1",
                "name": "knowledge_search",
                "args": {
                    "question": "什么是 RAG？"
                },
            }
        ]
    )

    final_response = FakeResponse(
        content="RAG 是检索增强生成。"
    )

    llm = FakeLLM(
        [
            first_response,
            final_response,
        ]
    )

    def fake_execute_tool(
        tool_call,
        documents,
        vector_store,
    ):
        return [
            {
                "content": "RAG 是检索增强生成。",
                "source": "rag_intro.md",
            }
        ]

    monkeypatch.setattr(
        agent,
        "execute_tool",
        fake_execute_tool,
    )

    tool_events = []
    result = agent.run_agent(
        question="什么是 RAG？",
        llm=llm,
        documents=[],
        vector_store=None,
        on_tool_event=tool_events.append,
    )

    assert result == "RAG 是检索增强生成。"
    assert tool_events == [{
        "tool": "knowledge_search",
        "arguments": {"question": "什么是 RAG？"},
        "result": [{"content": "RAG 是检索增强生成。", "source": "rag_intro.md"}],
    }]


def test_run_agent_streams_final_answer_after_tool_call(monkeypatch):
    class StreamingFakeLLM:
        def __init__(self):
            self.responses = [
                [AIMessageChunk(content="", tool_call_chunks=[{
                    "name": "knowledge_search",
                    "args": '{"question":"什么是 RAG？"}',
                    "id": "call_stream_1",
                    "index": 0,
                }])],
                [AIMessageChunk(content="RAG 是"), AIMessageChunk(content="检索增强生成。")],
            ]

        def stream(self, _messages, **_kwargs):
            return iter(self.responses.pop(0))

    monkeypatch.setattr(
        agent,
        "execute_tool",
        lambda *_args, **_kwargs: [{"content": "RAG 定义", "source": "rag.md"}],
    )
    streamed = []
    result = agent.run_agent(
        "什么是 RAG？",
        StreamingFakeLLM(),
        [],
        None,
        on_token=streamed.append,
    )

    assert result == "RAG 是检索增强生成。"
    assert streamed == ["RAG 是", "检索增强生成。"]


def test_run_agent_discards_tool_turn_preamble_during_streaming(monkeypatch):
    class PreambleStreamingLLM:
        def __init__(self):
            self.responses = [
                [
                    AIMessageChunk(content="I'll search the knowledge base for hybrid retrieval."),
                    AIMessageChunk(content="", tool_call_chunks=[{
                        "name": "knowledge_search",
                        "args": '{"question":"混合检索是什么？"}',
                        "id": "call_preamble_1",
                        "index": 0,
                    }]),
                ],
                [
                    AIMessageChunk(content="# 混合检索\n\n"),
                    AIMessageChunk(content="结合 BM25 与向量检索。"),
                ],
            ]

        def stream(self, _messages, **_kwargs):
            return iter(self.responses.pop(0))

    monkeypatch.setattr(
        agent,
        "execute_tool",
        lambda *_args, **_kwargs: [{"content": "混合检索定义", "source": "rag_build_intro.md"}],
    )
    streamed = []
    result = agent.run_agent(
        "混合检索是什么？",
        PreambleStreamingLLM(),
        [],
        None,
        on_token=streamed.append,
    )

    assert result == "# 混合检索\n\n结合 BM25 与向量检索。"
    assert streamed == ["# 混合检索\n\n", "结合 BM25 与向量检索。"]
    assert all("I'll search" not in chunk for chunk in streamed)


def test_run_agent_discards_tool_turn_preamble_without_stream(monkeypatch):
    llm = FakeLLM([
        FakeResponse(
            content="Let me look that up first.",
            tool_calls=[{
                "id": "call_sync_1",
                "name": "knowledge_search",
                "args": {"question": "什么是 RAG？"},
            }],
        ),
        FakeResponse(content="# RAG\n\n检索增强生成。"),
    ])
    monkeypatch.setattr(
        agent,
        "execute_tool",
        lambda *_args, **_kwargs: [{"content": "RAG 定义", "source": "rag_intro.md"}],
    )
    streamed = []
    result = agent.run_agent(
        "什么是 RAG？",
        llm,
        [],
        None,
        on_token=streamed.append,
    )

    assert result == "# RAG\n\n检索增强生成。"
    assert streamed == ["# RAG\n\n检索增强生成。"]


def test_run_agent_handles_multiple_tool_rounds(monkeypatch):
    responses = [
        FakeResponse(tool_calls=[{
            "id": f"call_{index}",
            "name": "knowledge_search",
            "args": {"question": f"查询 {index}"},
        }])
        for index in range(1, 4)
    ] + [FakeResponse(content="汇总答案")]
    llm = FakeLLM(responses)
    executed = []

    def fake_execute_tool(tool_call, documents, vector_store):
        executed.append(tool_call["args"]["question"])
        return [{"content": "检索结果"}]

    monkeypatch.setattr(agent, "execute_tool", fake_execute_tool)

    result = agent.run_agent("问题", llm, [], None)

    assert result == "汇总答案"
    assert executed == ["查询 1", "查询 2", "查询 3"]


def test_run_agent_stops_after_six_tool_rounds(monkeypatch):
    responses = [
        FakeResponse(tool_calls=[{
            "id": f"call_{index}",
            "name": "knowledge_search",
            "args": {"question": f"查询 {index}"},
        }])
        for index in range(1, 7)
    ] + [FakeResponse(content="达到上限后的回答")]
    llm = FakeLLM(responses)
    executed = []

    def fake_execute_tool(tool_call, documents, vector_store):
        executed.append(tool_call["args"]["question"])
        return []

    monkeypatch.setattr(agent, "execute_tool", fake_execute_tool)

    result = agent.run_agent("问题", llm, [], None)

    assert result == "达到上限后的回答"
    assert len(executed) == agent.MAX_TOOL_ROUNDS == 6
    assert llm.index == 7


def test_execute_list_knowledge_sources():
    documents = [
        Document(
            page_content="Agent",
            metadata={
                "source": "agent_intro.md"
            },
        ),
        Document(
            page_content="RAG",
            metadata={
                "source": "rag_intro.md"
            },
        ),
    ]

    tool_call = {
        "name": "list_knowledge_sources",
        "args": {},
    }

    result = agent.execute_tool(
        tool_call=tool_call,
        documents=documents,
        vector_store=None,
    )

    assert result == [
        "Agent 与核心概念",
        "RAG 基础入门",
    ]


def test_run_agent_prompt_enforces_chinese_source_names_and_search_returns_display_names():
    class EmptyVectorStore:
        def similarity_search_with_score(self, _question, k):
            return []

    docs = [
        Document(
            page_content="## 什么是混合检索\n\n混合检索结合 BM25 与向量检索。",
            metadata={"source": r"data\documents\rag_build_intro.md"},
        )
    ]
    search_result = agent.execute_tool(
        {"name": "knowledge_search", "args": {"question": "混合检索是什么"}},
        documents=docs,
        vector_store=EmptyVectorStore(),
    )
    assert search_result[0]["source"] == "RAG 搭建指南"

    llm = FakeLLM([FakeResponse(content="回答完成")])
    agent.run_agent("测试", llm, [], None)
    system_prompt = llm.messages[0][0]["content"]
    assert "中文名称" in system_prompt
    assert ".md" in system_prompt


def test_execute_tool_rejects_missing_required_argument():
    tool_call = {
        "name": "knowledge_search",
        "args": {},
    }

    with pytest.raises(ValueError, match="缺少必填参数：question"):
        agent.execute_tool(tool_call, documents=[], vector_store=None)


def test_execute_tool_rejects_wrong_argument_type():
    tool_call = {
        "name": "knowledge_search",
        "args": {"question": 42},
    }

    with pytest.raises(ValueError, match="参数 question 类型错误"):
        agent.execute_tool(tool_call, documents=[], vector_store=None)


def test_execute_tool_rejects_unknown_argument():
    tool_call = {
        "name": "list_knowledge_sources",
        "args": {"path": "private"},
    }

    with pytest.raises(ValueError, match="包含未知参数：path"):
        agent.execute_tool(tool_call, documents=[], vector_store=None)
