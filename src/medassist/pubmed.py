"""Retrieve PubMed article identifiers and metadata through NCBI E-utilities."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from typing import Iterable
from xml.etree import ElementTree

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

MAX_ARTICLES = 300


@dataclass(frozen=True)
class PubMedArticle:
    pmid: str
    title: str
    abstract: str
    journal: str
    authors: str
    publication_date: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _text(element: ElementTree.Element | None, default: str) -> str:
    """Return all nested XML text, not only ``element.text``."""
    if element is None:
        return default
    value = "".join(element.itertext()).strip()
    return value or default


class PubMedRetriever:
    SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    def __init__(
        self,
        *,
        email: str | None = None,
        api_key: str | None = None,
        tool: str | None = None,
        timeout: float = 30.0,
        session: requests.Session | None = None,
    ) -> None:
        self.email = email if email is not None else os.getenv("NCBI_EMAIL", "")
        self.api_key = api_key if api_key is not None else os.getenv("NCBI_API_KEY", "")
        self.tool = tool if tool is not None else os.getenv("NCBI_TOOL", "medassist_ai")
        self.timeout = timeout
        self.session = session or self._build_session()
        # NCBI permits a higher request rate when an API key is supplied.
        self.request_delay = 0.11 if self.api_key else 0.34

    @staticmethod
    def _build_session() -> requests.Session:
        retry = Retry(
            total=4,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
        )
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=retry))
        session.headers.update({"User-Agent": "MediAssistAI/1.0"})
        return session

    def _identity_params(self) -> dict[str, str]:
        params = {"tool": self.tool}
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _get_xml(self, url: str, params: dict[str, str | int]) -> ElementTree.Element:
        response = self.session.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        try:
            return ElementTree.fromstring(response.content)
        except ElementTree.ParseError as exc:
            raise RuntimeError("PubMed returned malformed XML") from exc

    def search_pubmed_articles(self, search_term: str, max_results: int = 100) -> list[str]:
        """Return up to 300 unique PMIDs matching ``search_term``."""
        if not search_term or not search_term.strip():
            raise ValueError("search_term must not be empty")
        if max_results < 1:
            raise ValueError("max_results must be at least 1")

        target = min(max_results, MAX_ARTICLES)
        pmids: list[str] = []
        seen: set[str] = set()

        for start in range(0, target, 100):
            batch_size = min(100, target - len(pmids))
            params: dict[str, str | int] = {
                "db": "pubmed",
                "term": search_term.strip(),
                "retmax": batch_size,
                "retstart": start,
                "retmode": "xml",
                "sort": "relevance",
                **self._identity_params(),
            }
            root = self._get_xml(self.SEARCH_URL, params)
            ids = [_text(node, "") for node in root.findall(".//Id")]
            ids = [pmid for pmid in ids if pmid and pmid not in seen]
            if not ids:
                break
            pmids.extend(ids)
            seen.update(ids)
            if len(pmids) >= target:
                break
            time.sleep(self.request_delay)

        return pmids[:target]

    @staticmethod
    def _publication_date(article: ElementTree.Element) -> str:
        pub_date = article.find(".//JournalIssue/PubDate")
        if pub_date is None:
            return "Unknown Date"
        year = _text(pub_date.find("Year"), "")
        month = _text(pub_date.find("Month"), "")
        day = _text(pub_date.find("Day"), "")
        if year:
            return " ".join(part for part in (year, month, day) if part)
        return _text(pub_date.find("MedlineDate"), "Unknown Date")

    @staticmethod
    def _abstract(article: ElementTree.Element) -> str:
        sections: list[str] = []
        for node in article.findall(".//Abstract/AbstractText"):
            content = _text(node, "")
            if not content:
                continue
            label = node.attrib.get("Label") or node.attrib.get("NlmCategory")
            sections.append(f"{label}: {content}" if label else content)
        return "\n".join(sections) if sections else "No Abstract"

    @staticmethod
    def _authors(article: ElementTree.Element) -> str:
        authors: list[str] = []
        for author in article.findall(".//AuthorList/Author"):
            collective = _text(author.find("CollectiveName"), "")
            if collective:
                authors.append(collective)
                continue
            first = _text(author.find("ForeName"), "")
            last = _text(author.find("LastName"), "")
            name = " ".join(part for part in (first, last) if part)
            if name:
                authors.append(name)
        return ", ".join(authors) if authors else "No Authors"

    @classmethod
    def _parse_article(cls, node: ElementTree.Element) -> PubMedArticle:
        return PubMedArticle(
            pmid=_text(node.find(".//MedlineCitation/PMID"), "Unknown PMID"),
            title=_text(node.find(".//Article/ArticleTitle"), "No Title"),
            abstract=cls._abstract(node),
            journal=_text(node.find(".//Article/Journal/Title"), "Unknown Journal"),
            authors=cls._authors(node),
            publication_date=cls._publication_date(node),
        )

    def fetch_pubmed_abstracts(self, pmid_list: Iterable[str]) -> list[dict[str, str]]:
        """Fetch article metadata for at most 300 PMIDs in batches of 100."""
        unique_pmids = list(dict.fromkeys(str(pmid).strip() for pmid in pmid_list if str(pmid).strip()))
        unique_pmids = unique_pmids[:MAX_ARTICLES]
        articles: list[PubMedArticle] = []

        for start in range(0, len(unique_pmids), 100):
            batch = unique_pmids[start : start + 100]
            params: dict[str, str | int] = {
                "db": "pubmed",
                "id": ",".join(batch),
                "retmode": "xml",
                **self._identity_params(),
            }
            root = self._get_xml(self.FETCH_URL, params)
            articles.extend(self._parse_article(node) for node in root.findall(".//PubmedArticle"))
            if start + 100 < len(unique_pmids):
                time.sleep(self.request_delay)

        return [article.to_dict() for article in articles]

