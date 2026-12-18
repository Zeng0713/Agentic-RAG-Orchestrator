from pathlib import Path

from src.document_titles import BUILTIN_DOCUMENT_TITLES, UNKNOWN_SOURCE, get_document_display_name


def test_all_builtin_markdown_files_have_unique_chinese_display_names():
    docs_dir = Path(__file__).parents[1] / "data" / "documents"
    files = {path.name for path in docs_dir.glob("*.md")}
    assert files == set(BUILTIN_DOCUMENT_TITLES)

    titles = list(BUILTIN_DOCUMENT_TITLES.values())
    assert len(titles) == len(set(titles))
    assert all(title and not title.endswith(".md") for title in titles)


def test_get_document_display_name_handles_builtin_paths_uploads_and_edge_cases():
    assert get_document_display_name("rag_intro.md") == "RAG 基础入门"
    assert get_document_display_name(r"D:\repo\data\documents\Retrieval_Quality_Guide.MD") == "检索质量与评估"
    assert get_document_display_name("Agentic RAG 编排") == "Agentic RAG 编排"
    assert get_document_display_name("rag_intro.md", origin="upload") == "rag_intro.md"
    assert get_document_display_name(r"C:\uploads\团队规范.md", origin="upload") == "团队规范.md"
    assert get_document_display_name("custom.txt") == "custom.txt"
    assert get_document_display_name("") == UNKNOWN_SOURCE
    assert get_document_display_name("   ") == UNKNOWN_SOURCE
    assert get_document_display_name(None) == UNKNOWN_SOURCE
    assert get_document_display_name("..") == UNKNOWN_SOURCE
