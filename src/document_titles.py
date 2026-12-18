"""Single source of truth for built-in document display names."""

from pathlib import Path

UNKNOWN_SOURCE = "未知来源"

BUILTIN_DOCUMENT_TITLES: dict[str, str] = {
    "agent_intro.md": "Agent 与核心概念",
    "rag_intro.md": "RAG 基础入门",
    "rag_build_intro.md": "RAG 搭建指南",
    "agentic_rag_build_intro.md": "Agentic RAG 编排",
    "retrieval_quality_guide.md": "检索质量与评估",
    "project_operations_guide.md": "项目使用与排障",
}

_BUILTIN_TITLES_BY_LOWER = {
    filename.casefold(): title
    for filename, title in BUILTIN_DOCUMENT_TITLES.items()
}
_BUILTIN_DISPLAY_NAMES = frozenset(BUILTIN_DOCUMENT_TITLES.values())


def get_document_display_name(source, *, origin=None) -> str:
    """Resolve a path or filename into its user-facing display name.

    Built-in documents map to unified Chinese titles; user-uploaded and custom
    documents keep their sanitized filename without server directory paths.
    """
    if source is None:
        return UNKNOWN_SOURCE
    text = str(source).strip()
    if not text:
        return UNKNOWN_SOURCE
    if origin != "upload" and text in _BUILTIN_DISPLAY_NAMES:
        return text

    leaf = Path(text.replace("\\", "/")).name.strip()
    if not leaf or leaf in {".", ".."}:
        return UNKNOWN_SOURCE
    if origin == "upload":
        return leaf
    return (
        BUILTIN_DOCUMENT_TITLES.get(leaf)
        or _BUILTIN_TITLES_BY_LOWER.get(leaf.casefold())
        or leaf
    )
