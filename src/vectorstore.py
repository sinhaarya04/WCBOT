"""
FAISS vector store builder and loader for World Cup historical data.

Provides functions to build, save, load, and cache a FAISS index
backed by OpenAI text-embedding-3-small embeddings.
"""

from __future__ import annotations

import os
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

DEFAULT_CACHE_DIR = "hackathon/data/faiss_index/"

_EMBEDDING_MODEL = "text-embedding-3-small"


def _get_embeddings() -> OpenAIEmbeddings:
    """Return a shared embeddings instance."""
    return OpenAIEmbeddings(model=_EMBEDDING_MODEL)


def build_vectorstore(documents: list[Document]) -> FAISS:
    """Embed documents and build a FAISS index.

    Args:
        documents: List of LangChain Document objects to index.

    Returns:
        A FAISS vectorstore ready for similarity search.

    Raises:
        ValueError: If the documents list is empty.
    """
    if not documents:
        raise ValueError("Cannot build a vectorstore from an empty document list.")

    embeddings = _get_embeddings()
    vectorstore = FAISS.from_documents(documents, embeddings)
    return vectorstore


def save_vectorstore(vs: FAISS, path: str) -> None:
    """Persist a FAISS vectorstore to disk.

    Args:
        vs: The FAISS vectorstore to save.
        path: Directory path where the index will be written.
    """
    Path(path).mkdir(parents=True, exist_ok=True)
    vs.save_local(path)


def load_vectorstore(path: str) -> FAISS:
    """Load a previously saved FAISS vectorstore from disk.

    Args:
        path: Directory path containing the saved index.

    Returns:
        The loaded FAISS vectorstore.

    Raises:
        FileNotFoundError: If the index directory does not exist.
    """
    if not os.path.isdir(path):
        raise FileNotFoundError(f"No FAISS index found at: {path}")

    embeddings = _get_embeddings()
    vectorstore = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    return vectorstore


def get_or_build_vectorstore(
    documents: list[Document],
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> FAISS:
    """Load vectorstore from cache if it exists, otherwise build and save it.

    This is the recommended entry point. On first run it embeds all
    documents and writes the index to *cache_dir*. Subsequent calls
    skip embedding and load directly from disk.

    Args:
        documents: List of LangChain Document objects to index.
        cache_dir: Directory for the cached FAISS index.
                   Defaults to ``hackathon/data/faiss_index/``.

    Returns:
        A FAISS vectorstore ready for similarity search.
    """
    index_file = os.path.join(cache_dir, "index.faiss")

    if os.path.isfile(index_file):
        return load_vectorstore(cache_dir)

    vectorstore = build_vectorstore(documents)
    save_vectorstore(vectorstore, cache_dir)
    return vectorstore
