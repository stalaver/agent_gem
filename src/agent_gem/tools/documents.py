"""
Document ingestion and RAG (Retrieval-Augmented Generation) tools.

Ingests PDFs (earnings call transcripts, annual reports, analyst reports, etc.)
into a local ChromaDB vector store using nomic-embed-text embeddings via Ollama.
Persists across sessions — ingest once, query many times.
"""

from collections import Counter
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_ollama import OllamaEmbeddings

from agent_gem.config import settings

try:
    from langchain_community.document_loaders import PyPDFLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    _PDF_DEPS_AVAILABLE = True
except ImportError:
    _PDF_DEPS_AVAILABLE = False


@lru_cache(maxsize=1)
def _get_vectorstore() -> Chroma:
    """Build and cache the ChromaDB vector store.

    Construction is deferred until first call so that importing this module
    does not attempt a connection to Ollama.
    """
    embeddings = OllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )
    return Chroma(
        collection_name="agent_gem_docs",
        embedding_function=embeddings,
        persist_directory=str(settings.resolved_chroma_db_path()),
    )


@tool
def ingest_pdf(path: str) -> str:
    """
    Ingest a PDF document (earnings call transcript, annual report, analyst note, etc.)
    into the local knowledge base for later retrieval.

    The document will be chunked, embedded using nomic-embed-text via Ollama, and
    stored in ChromaDB. After ingestion, use query_documents to retrieve relevant passages.

    You can also ingest a whole folder: provide a directory path and all PDFs inside
    will be ingested.

    Args:
        path: Absolute or relative path to a PDF file or directory containing PDFs.
    """
    p = Path(path).expanduser().resolve()

    if not p.exists():
        return f"Path does not exist: {path}"

    pdf_files: list[Path] = []
    if p.is_dir():
        pdf_files = list(p.glob("*.pdf")) + list(p.glob("**/*.pdf"))
        if not pdf_files:
            return f"No PDF files found in directory: {path}"
    elif p.suffix.lower() == ".pdf":
        pdf_files = [p]
    else:
        return f"Not a PDF file or directory: {path}"

    if not _PDF_DEPS_AVAILABLE:
        return (
            "Missing dependencies for PDF ingestion.\n"
            "Run: pip install langchain-community pypdf langchain-chroma"
        )

    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        vs = _get_vectorstore()
        results: list[str] = []

        for pdf_path in pdf_files:
            try:
                loader = PyPDFLoader(str(pdf_path))
                pages = loader.load()
                chunks = splitter.split_documents(pages)

                # Enrich metadata
                for chunk in chunks:
                    chunk.metadata["source_file"] = pdf_path.name
                    chunk.metadata["source_path"] = str(pdf_path)

                vs.add_documents(chunks)
                results.append(f"Ingested: {pdf_path.name} ({len(pages)} pages, {len(chunks)} chunks)")
            except Exception as exc:
                results.append(f"Failed to ingest {pdf_path.name}: {exc}")

        return "\n".join(results)

    except Exception as exc:
        return f"Ingestion error: {exc}"


@tool
def query_documents(query: str, top_k: int | None = None) -> str:
    """
    Search the ingested document knowledge base (earnings call transcripts, reports,
    filings) for passages relevant to the query.

    Use this when the user asks questions like:
    - "What did the CEO say about margins in the last earnings call?"
    - "What guidance did management give for next year?"
    - "What risks did the company identify in their 10-K?"

    Requires documents to have been ingested first via the ingest_pdf tool or
    the /ingest command.

    Args:
        query: Natural language query to search the document store.
        top_k: Number of document chunks to retrieve (defaults to configured value).
    """
    k = top_k or settings.rag_top_k
    try:
        vs = _get_vectorstore()
        docs = vs.similarity_search(query, k=k)

        if not docs:
            return (
                "No relevant documents found. Have you ingested any PDFs yet? "
                "Use the ingest_pdf tool or the /ingest command."
            )

        lines = [f"## Document excerpts for: \"{query}\"\n"]
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source_file", "unknown")
            page = doc.metadata.get("page", "")
            page_str = f", page {page + 1}" if page != "" else ""
            lines.append(f"**[{i}] {source}{page_str}**")
            lines.append(doc.page_content.strip())
            lines.append("")

        return "\n".join(lines)

    except Exception as exc:
        return f"Document query error: {exc}"


@tool
def list_documents() -> str:
    """
    List all documents that have been ingested into the knowledge base.
    Shows source file names and the number of chunks stored per document.
    """
    try:
        vs = _get_vectorstore()
        results = vs.get(include=["metadatas"])
        metadatas = results.get("metadatas", [])

        if not metadatas:
            return "No documents have been ingested yet. Use /ingest <path> to add PDFs."

        counts = Counter(m.get("source_file", "unknown") for m in metadatas)

        lines = ["## Ingested Documents\n"]
        for name, count in sorted(counts.items()):
            lines.append(f"- **{name}** — {count} chunks")
        lines.append(f"\nTotal: {len(metadatas)} chunks across {len(counts)} document(s).")
        return "\n".join(lines)

    except Exception as exc:
        return f"Error listing documents: {exc}"


DOCUMENT_TOOLS = [ingest_pdf, query_documents, list_documents]
