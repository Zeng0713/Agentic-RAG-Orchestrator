from src.document_titles import get_document_display_name
from src.retriever import retrieve_documents


def _display_source(source, origin=None):
    return get_document_display_name(source, origin=origin)

def knowledge_search(
    question,
    documents,
    vector_store,
):
    retrieved_docs = retrieve_documents(
        question=question,
        documents=documents,
        vector_store=vector_store,
    )

    results = []

    for index, doc in enumerate(
        retrieved_docs,
        start=1,
    ):
        results.append(
            {
                "index": index,
                "content": doc.page_content,
                "source": _display_source(
                    doc.metadata.get("source"),
                    origin=doc.metadata.get("origin"),
                ),
            }
        )

    return results

def list_knowledge_sources(documents):
    sources = []

    for doc in documents:
        display_source = _display_source(
            doc.metadata.get("source"),
            origin=doc.metadata.get("origin"),
        )
        if display_source not in sources:
            sources.append(display_source)

    return sources
