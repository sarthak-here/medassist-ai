"""Create, populate, query, and delete persistent Chroma collections."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import chromadb


@dataclass(frozen=True)
class RetrievedArticle:
    pmid: str
    document: str
    metadata: dict[str, Any]
    distance: float | None


class ChromaArticleStore:
    def __init__(
        self,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
        embedding_model: str | None = None,
        embedding_function: Any | None = None,
    ) -> None:
        self.persist_directory = Path(
            persist_directory or os.getenv("CHROMA_PATH", "./chroma_db")
        )
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or os.getenv(
            "CHROMA_COLLECTION", "intermittent_fasting_articles"
        )
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.embedding_model = embedding_model or os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        # Loading a transformer can take several seconds. Keep it lazy so the
        # Streamlit client renders immediately and loads embeddings only when
        # the user ingests or queries documents.
        self._embedding_function = embedding_function

    def _get_embedding_function(self):
        if self._embedding_function is None:
            from chromadb.utils import embedding_functions

            self._embedding_function = (
                embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=self.embedding_model
                )
            )
        return self._embedding_function

    def get_or_create_collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._get_embedding_function(),
            metadata={"hnsw:space": "cosine", "domain": "intermittent_fasting"},
        )

    def delete_collection(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception as exc:
            if "does not exist" not in str(exc).lower():
                raise

    def count(self) -> int:
        database_file = self.persist_directory / "chroma.sqlite3"
        if database_file.exists():
            # Chroma reconstructs the configured embedding function when
            # get_collection() is called. For a simple count that needlessly
            # loads MiniLM and blocks the Streamlit landing page. Read the
            # collection's metadata segment directly instead.
            try:
                connection = sqlite3.connect(
                    f"file:{database_file.as_posix()}?mode=ro", uri=True
                )
                try:
                    row = connection.execute(
                        """
                        SELECT COUNT(*)
                        FROM embeddings AS e
                        JOIN segments AS s ON e.segment_id = s.id
                        JOIN collections AS c ON s.collection = c.id
                        WHERE c.name = ? AND s.scope = 'METADATA'
                        """,
                        (self.collection_name,),
                    ).fetchone()
                    return int(row[0]) if row else 0
                finally:
                    connection.close()
            except sqlite3.Error:
                # Fall back to the public API if Chroma changes its internal
                # persistence schema in a future release.
                pass
        try:
            # Counting does not require an embedding model. This keeps status
            # metrics fast and avoids blocking the first UI render.
            return self.client.get_collection(self.collection_name).count()
        except Exception as exc:
            if "does not exist" in str(exc).lower():
                return 0
            raise

    @staticmethod
    def _document(article: dict[str, Any]) -> str:
        return f"Title: {article.get('title', 'No Title')}\n\nAbstract: {article.get('abstract', 'No Abstract')}"

    @staticmethod
    def _metadata(article: dict[str, Any]) -> dict[str, str]:
        # Chroma metadata values must be scalar, so normalize every field.
        return {
            "pmid": str(article.get("pmid", "")),
            "title": str(article.get("title", "No Title")),
            "journal": str(article.get("journal", "Unknown Journal")),
            "authors": str(article.get("authors", "No Authors")),
            "publication_date": str(article.get("publication_date", "Unknown Date")),
            "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{article.get('pmid', '')}/",
        }

    def ingest_articles(self, articles: Iterable[dict[str, Any]]) -> int:
        """Upsert articles by PMID and return the number supplied."""
        prepared = [article for article in articles if str(article.get("pmid", "")).strip()]
        if not prepared:
            return 0

        collection = self.get_or_create_collection()
        collection.upsert(
            ids=[str(article["pmid"]) for article in prepared],
            documents=[self._document(article) for article in prepared],
            metadatas=[self._metadata(article) for article in prepared],
        )
        return len(prepared)

    def query(self, question: str, n_results: int = 5) -> list[RetrievedArticle]:
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        collection = self.get_or_create_collection()
        count = collection.count()
        if count == 0:
            return []

        result = collection.query(
            query_texts=[question.strip()],
            n_results=min(max(1, n_results), count),
            include=["documents", "metadatas", "distances"],
        )
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        retrieved: list[RetrievedArticle] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            metadata = metadata or {}
            retrieved.append(
                RetrievedArticle(
                    pmid=str(metadata.get("pmid", "")),
                    document=document,
                    metadata=dict(metadata),
                    distance=float(distance) if distance is not None else None,
                )
            )
        return retrieved

