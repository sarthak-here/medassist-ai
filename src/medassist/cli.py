"""Command-line interface for ingestion, retrieval, and RAG answers."""

from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

from .pubmed import PubMedRetriever
from .rag import MediAssistRAG
from .vector_store import ChromaArticleStore

DEFAULT_SEARCH = (
    '"intermittent fasting" AND (obesity OR "type 2 diabetes" OR metabolic)'
)


def positive_int(value: str) -> int:
    """argparse type that rejects zero and negative counts with a clear message."""
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number") from exc
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {number}")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MediAssist AI PubMed RAG pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Retrieve PubMed articles and ingest them")
    ingest.add_argument("--search", default=DEFAULT_SEARCH)
    ingest.add_argument("--max-results", type=positive_int, default=100)

    retrieve = subparsers.add_parser("retrieve", help="Inspect retrieved Chroma documents")
    retrieve.add_argument("query")
    retrieve.add_argument("--top-k", type=positive_int, default=5)

    ask = subparsers.add_parser("ask", help="Generate an evidence-grounded answer with Groq")
    ask.add_argument("query")
    ask.add_argument("--top-k", type=positive_int, default=5)

    subparsers.add_parser("count", help="Show how many articles are stored")
    return parser


def main() -> None:
    load_dotenv()
    args = build_parser().parse_args()
    store = ChromaArticleStore()

    if args.command == "ingest":
        retriever = PubMedRetriever()
        pmids = retriever.search_pubmed_articles(args.search, args.max_results)
        articles = retriever.fetch_pubmed_abstracts(pmids)
        ingested = store.ingest_articles(articles)
        print(f"Retrieved {len(pmids)} PMIDs, parsed {len(articles)} articles, ingested {ingested}.")
        print(f"Collection now contains {store.count()} articles.")
    elif args.command == "retrieve":
        results = store.query(args.query, args.top_k)
        print(json.dumps([
            {
                "pmid": result.pmid,
                "distance": result.distance,
                "title": result.metadata.get("title"),
                "url": result.metadata.get("pubmed_url"),
            }
            for result in results
        ], indent=2))
    elif args.command == "ask":
        response = MediAssistRAG(store).answer(args.query, args.top_k)
        print(response.answer)
        if response.sources:
            print("\nSources:")
            for source in response.sources:
                print(f"- PMID {source['pmid']}: {source['title']} ({source['url']})")
        print(f"\nModel: {response.model}")
    elif args.command == "count":
        print(store.count())


if __name__ == "__main__":
    main()

