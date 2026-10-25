"""Pure formatting helpers shared by the Streamlit interface and tests."""

from __future__ import annotations

from typing import Any


def article_label(article: dict[str, Any], max_title_length: int = 78) -> str:
    title = str(article.get("title", "Untitled article")).strip()
    if len(title) > max_title_length:
        title = f"{title[: max_title_length - 1].rstrip()}…"
    return f"{title} · PMID {article.get('pmid', 'Unknown')}"


def evidence_strength(distance: float | None) -> str:
    """Convert cosine distance to a cautious, user-readable match label."""
    if distance is None:
        return "Retrieved"
    if distance <= 0.25:
        return "Strong match"
    if distance <= 0.45:
        return "Good match"
    return "Related"

