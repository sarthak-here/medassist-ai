"""Retrieval-augmented answer generation for MediAssist AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from groq import BadRequestError, Groq, NotFoundError

from .vector_store import ChromaArticleStore, RetrievedArticle

SYSTEM_MESSAGE = """You are MediAssist AI, an evidence-synthesis assistant for healthcare professionals.
Use only the PubMed context supplied by the user message. Distinguish study findings from clinical
recommendations, mention uncertainty or conflicting evidence, and never invent results. If the
context is insufficient, say so. This is research support, not individual medical advice."""

PROMPT_TEMPLATE = """Answer the QUERY using only the CONTEXT below.

Requirements:
- Synthesize the evidence instead of treating one paper as medical consensus.
- Cite supporting articles inline using their PMID, for example [PMID: 12345678].
- State important limitations, uncertainty, or disagreement between studies.
- If the retrieved documents do not answer the query, say that the evidence provided is insufficient.
- End with: "This summary is for research support and is not individual medical advice."

CONTEXT:
{context}

QUERY:
{query}

EVIDENCE-BASED RESPONSE:"""


@dataclass(frozen=True)
class RAGResponse:
    answer: str
    model: str
    sources: list[dict[str, str]]
    retrieved_documents: list[RetrievedArticle]


def build_context(documents: list[RetrievedArticle], max_chars: int = 24_000) -> str:
    blocks: list[str] = []
    used = 0
    for index, item in enumerate(documents, start=1):
        block = (
            f"[Article {index} | PMID: {item.pmid} | "
            f"Journal: {item.metadata.get('journal', 'Unknown Journal')} | "
            f"Published: {item.metadata.get('publication_date', 'Unknown Date')}]\n"
            f"{item.document}"
        )
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n---\n\n".join(blocks)


def create_prompt(context: str, query: str) -> str:
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    return PROMPT_TEMPLATE.format(context=context or "No relevant documents retrieved.", query=query.strip())


class MediAssistRAG:
    def __init__(
        self,
        store: ChromaArticleStore,
        *,
        client: Any | None = None,
        model: str | None = None,
        fallback_model: str | None = None,
    ) -> None:
        self.store = store
        self.client = client or Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.fallback_model = fallback_model or os.getenv(
            "GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b"
        )

    def _completion(self, prompt: str, model: str):
        return self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_completion_tokens=1_200,
        )

    def answer(self, query: str, n_results: int = 5) -> RAGResponse:
        documents = self.store.query(query, n_results=n_results)
        if not documents:
            return RAGResponse(
                answer=(
                    "No relevant PubMed documents are available in the collection. "
                    "Run the ingestion command before asking questions."
                ),
                model="not-called",
                sources=[],
                retrieved_documents=[],
            )

        prompt = create_prompt(build_context(documents), query)
        used_model = self.model
        try:
            completion = self._completion(prompt, used_model)
        except (BadRequestError, NotFoundError) as exc:
            # The task names Llama 3, but Groq retired standard access to that
            # model in 2026. Fall back only for model-not-available failures.
            message = str(exc).lower()
            if used_model == self.fallback_model or not any(
                phrase in message for phrase in ("model", "decommission", "not found", "does not exist")
            ):
                raise
            used_model = self.fallback_model
            completion = self._completion(prompt, used_model)

        answer = completion.choices[0].message.content.strip()
        sources = [
            {
                "pmid": item.pmid,
                "title": str(item.metadata.get("title", "No Title")),
                "url": str(item.metadata.get("pubmed_url", "")),
            }
            for item in documents
        ]
        return RAGResponse(answer, used_model, sources, documents)

