from medassist.vector_store import ChromaArticleStore

from conftest import DeterministicEmbedding


def sample_article(pmid: str, title: str, abstract: str):
    return {
        "pmid": pmid,
        "title": title,
        "abstract": abstract,
        "journal": "Nutrition Research",
        "authors": "A Researcher",
        "publication_date": "2025",
    }


def test_ingest_is_idempotent_and_query_returns_metadata(tmp_path):
    store = ChromaArticleStore(
        tmp_path / "chroma",
        "test_articles",
        embedding_function=DeterministicEmbedding(),
    )
    articles = [
        sample_article("1", "Intermittent fasting and obesity", "Weight outcomes were studied."),
        sample_article("2", "Fasting and diabetes", "Glycemic outcomes were studied."),
    ]
    assert store.ingest_articles(articles) == 2
    assert store.ingest_articles(articles) == 2
    assert store.count() == 2

    results = store.query("glycemic diabetes", n_results=2)
    assert len(results) == 2
    assert {result.pmid for result in results} == {"1", "2"}
    assert all(result.metadata["pubmed_url"].startswith("https://pubmed.ncbi.nlm.nih.gov/") for result in results)

