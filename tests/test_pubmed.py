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

