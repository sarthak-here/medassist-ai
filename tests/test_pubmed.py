from xml.etree import ElementTree

from medassist.pubmed import MAX_ARTICLES, PubMedRetriever


def test_parse_article_preserves_nested_text_and_structured_abstract():
    node = ElementTree.fromstring("""
    <PubmedArticle><MedlineCitation><PMID>123</PMID><Article>
      <ArticleTitle>Effects of <i>intermittent fasting</i></ArticleTitle>
      <Abstract>
        <AbstractText Label="BACKGROUND">Background text.</AbstractText>
        <AbstractText Label="RESULTS">Result text.</AbstractText>
      </Abstract>
      <Journal><Title>Test Journal</Title><JournalIssue><PubDate>
        <Year>2025</Year><Month>Oct</Month>
      </PubDate></JournalIssue></Journal>
      <AuthorList><Author><ForeName>Ada</ForeName><LastName>Lovelace</LastName></Author></AuthorList>
    </Article></MedlineCitation></PubmedArticle>
    """)
    article = PubMedRetriever._parse_article(node)
    assert article.pmid == "123"
    assert article.title == "Effects of intermittent fasting"
    assert "BACKGROUND: Background text." in article.abstract
    assert article.authors == "Ada Lovelace"
    assert article.publication_date == "2025 Oct"


def test_article_limit_is_300():
    assert MAX_ARTICLES == 300



class _FakeResponse:
    def __init__(self, ids):
        self.content = ("<eSearchResult><IdList>" + "".join(f"<Id>{i}</Id>" for i in ids) + "</IdList></eSearchResult>").encode()

    def raise_for_status(self):
        pass


class _FakeSession:
    """Serves one page of PMIDs per call and records the request params."""

    def __init__(self, pages):
        self.pages = list(pages)
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append(dict(params))
        return _FakeResponse(self.pages.pop(0) if self.pages else [])


def test_search_pages_deduplicates_and_caps_at_target(monkeypatch):
    monkeypatch.setattr("medassist.pubmed.time.sleep", lambda _: None)
    first = [str(i) for i in range(100)]
    second = ["99"] + [str(i) for i in range(100, 199)]  # one duplicate across pages
    session = _FakeSession([first, second])
    pmids = PubMedRetriever(session=session, email="", api_key="").search_pubmed_articles("fasting", 150)
    assert len(pmids) == 150
    assert len(set(pmids)) == 150
    assert [call["retstart"] for call in session.calls] == [0, 100]
    assert session.calls[1]["retmax"] == 50


def test_search_stops_when_pubmed_runs_out(monkeypatch):
    monkeypatch.setattr("medassist.pubmed.time.sleep", lambda _: None)
    session = _FakeSession([["1", "2", "3"]])
    pmids = PubMedRetriever(session=session, email="", api_key="").search_pubmed_articles("rare", 300)
    assert pmids == ["1", "2", "3"]
    assert len(session.calls) == 2


def test_parse_article_falls_back_for_medline_date_and_collective_authors():
    node = ElementTree.fromstring("""
    <PubmedArticle><MedlineCitation><PMID>456</PMID><Article>
      <ArticleTitle>Group study</ArticleTitle>
      <Journal><Title>J</Title><JournalIssue><PubDate>
        <MedlineDate>2019 Nov-Dec</MedlineDate>
      </PubDate></JournalIssue></Journal>
      <AuthorList>
        <Author><CollectiveName>Fasting Trial Group</CollectiveName></Author>
        <Author><LastName>Curie</LastName></Author>
      </AuthorList>
    </Article></MedlineCitation></PubmedArticle>
    """)
    article = PubMedRetriever._parse_article(node)
    assert article.publication_date == "2019 Nov-Dec"
    assert article.authors == "Fasting Trial Group, Curie"
    assert article.abstract == "No Abstract"
