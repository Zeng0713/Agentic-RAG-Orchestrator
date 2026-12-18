import json
from src.tool_schemas import TOOL_SCHEMAS
from src.tool_registry import get_tool
from src.conversation_context import INPUT_BUDGET, clip, size, trim_history

MAX_TOOL_ROUNDS = 6
MAX_CONVERSATION_TURNS = 6
TOOL_PREAMBLE_BUFFER_CHARS = 180


def _message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    return ""


def _invoke(llm, messages, tools=None, on_token=None):
    # Drop complete older assistant/tool groups, never leave an orphan tool reply.
    while size([getattr(m, "model_dump", lambda: m)() for m in messages]) + size(tools or []) > INPUT_BUDGET:
        current_user = max((i for i, m in enumerate(messages)
                            if isinstance(m, dict) and m.get("role") == "user"), default=1)
        if current_user >= 3:
            del messages[1:3]
            continue
        groups = [i for i, m in enumerate(messages) if getattr(m, "tool_calls", None)]
        if len(groups) <= 1:
            raise ValueError("问题或工具结果超过上下文预算，请缩短问题")
        start = groups[0]
        end = start + 1
        while end < len(messages) and isinstance(messages[end], dict) and messages[end].get("role") == "tool":
            end += 1
        del messages[start:end]
    kwargs = {"tools": tools} if tools is not None else {}
    if on_token is None:
        return llm.invoke(messages, **kwargs)
    if not hasattr(llm, "stream"):
        response = llm.invoke(messages, **kwargs)
        if not getattr(response, "tool_calls", None):
            text = _message_text(response.content)
            if text:
                on_token(text)
        return response

    response = None
    # 工具决策轮先短暂缓冲开头文本，若模型紧接着发起 tool_calls 则直接丢弃过渡废话
    buffering = tools is not None
    buffered_tokens = []
    buffered_chars = 0
    saw_tool_call = False

    for chunk in llm.stream(messages, **kwargs):
        response = chunk if response is None else response + chunk
        if getattr(chunk, "tool_call_chunks", None) or getattr(chunk, "tool_calls", None):
            saw_tool_call = True
            buffered_tokens.clear()
            buffering = False
            continue

        text = _message_text(chunk.content)
        if not text or saw_tool_call:
            continue

        if buffering:
            buffered_tokens.append(text)
            buffered_chars += len(text)
            if buffered_chars >= TOOL_PREAMBLE_BUFFER_CHARS:
                buffering = False
                for buffered in buffered_tokens:
                    on_token(buffered)
                buffered_tokens.clear()
        else:
            on_token(text)

    if response is None:
        return llm.invoke(messages, **kwargs)
    if buffered_tokens and not getattr(response, "tool_calls", None):
        for buffered in buffered_tokens:
            on_token(buffered)
    return response


def add_conversation_turn(history, question, answer):
    """Append one completed exchange and retain only the latest turns."""
    history.extend([
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ])
    del history[:-2 * MAX_CONVERSATION_TURNS]


def select_tool(question, llm):
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个知识库助手。"
                "请根据用户问题判断是否需要调用工具。"
                "需要查询具体知识时使用 knowledge_search；"
                "需要查看知识库有哪些资料来源时使用 "
                "list_knowledge_sources。"
            ),
        },
        {
            "role": "user",
            "content": question,
        },
    ]

    response = llm.invoke(
        messages,
        tools=TOOL_SCHEMAS,
    )

    return response

def execute_tool(
    tool_call,
    documents,
    vector_store,
):
    if not isinstance(tool_call, dict):
        raise ValueError("工具调用必须是对象")

    tool_name = tool_call.get("name")
    arguments = tool_call.get("args")

    tool = get_tool(tool_name)
    schema = next(
        item["function"]
        for item in TOOL_SCHEMAS
        if item["function"]["name"] == tool_name
    )
    parameters = schema["parameters"]

    if not isinstance(arguments, dict):
        raise ValueError(f"工具 {tool_name} 的参数必须是对象")

    properties = parameters.get("properties", {})
    required = parameters.get("required", [])

    missing = [key for key in required if key not in arguments]
    if missing:
        raise ValueError(
            f"工具 {tool_name} 缺少必填参数：{', '.join(missing)}"
        )

    unexpected = set(arguments) - set(properties)
    if unexpected:
        raise ValueError(
            f"工具 {tool_name} 包含未知参数：{', '.join(sorted(unexpected))}"
        )

    for key, value in arguments.items():
        expected_type = properties[key].get("type")
        valid = {
            "string": lambda item: isinstance(item, str),
            "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "boolean": lambda item: isinstance(item, bool),
            "object": lambda item: isinstance(item, dict),
            "array": lambda item: isinstance(item, list),
        }.get(expected_type)
        if valid and not valid(value):
            raise ValueError(
                f"工具 {tool_name} 参数 {key} 类型错误，预期 {expected_type}"
            )

    if tool_name == "knowledge_search":
        return tool(
            question=arguments["question"],
            documents=documents,
            vector_store=vector_store,
        )

    if tool_name == "list_knowledge_sources":
        return tool(
            documents=documents,
        )

    raise ValueError(
        f"无法执行工具：{tool_name}"
    )
def run_agent(
    question,
    llm,
    documents,
    vector_store,
    history=None,
    on_tool_event=None,
    on_token=None,
):
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个知识库助手。"
                "回答知识库相关问题时，"
                "请根据需要调用提供的工具。"
                "需要查询具体知识时使用 "
                "knowledge_search；"
                "需要查看知识库有哪些资料来源时使用 "
                "list_knowledge_sources。"
                "如果用户使用‘它’、‘这个’等指代或提出追问，"
                "请结合对话历史理解其含义；调用知识搜索时，"
                "将问题整理为独立、完整的检索问题。"
                "需要调用工具时，请直接发起工具调用，"
                "不要先输出英文或任何过渡性说明文字。"
                "工具返回结果后，请使用清晰、规范的中文根据工具结果"
                "生成最终回答，不要编造资料中没有的信息。"
                "若在回答中提及参考文档名称，请严格使用工具结果 `source` 字段返回的中文名称"
                "（例如“Agent 与核心概念”“Agentic RAG 编排”），"
                "严禁输出原始英文 `.md` 文件名或服务器路径。"
            ),
        },
    ]
    if history:
        messages.extend(trim_history(history))
    messages.append({"role": "user", "content": question})

    for _ in range(MAX_TOOL_ROUNDS):
        response = _invoke(
            llm,
            messages,
            tools=TOOL_SCHEMAS,
            on_token=on_token,
        )

        if not response.tool_calls:
            return response.content

        messages.append(response)

        for tool_call in response.tool_calls:
            result = execute_tool(
                tool_call=tool_call,
                documents=documents,
                vector_store=vector_store,
            )
            if isinstance(result, list):
                result = [
                    {**item, "content": clip(item["content"], 1800)}
                    if isinstance(item, dict) and "content" in item else item
                    for item in result
                ]

            if on_tool_event:
                on_tool_event({
                    "tool": tool_call.get("name", "unknown"),
                    "arguments": tool_call.get("args", {}),
                    "result": result,
                })

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": json.dumps(
                        result,
                        ensure_ascii=False,
                    ),
                }
            )

    messages.append(
        {
            "role": "system",
            "content": (
                "工具调用轮数已达到上限。请勿再调用或输出工具调用标记；"
                "请直接使用已有工具结果回答用户，并说明资料不足之处。"
            ),
        }
    )
    final_response = _invoke(llm, messages, on_token=on_token)
    return final_response.content
