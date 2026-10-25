from medassist.ui_helpers import article_label, evidence_strength


def test_article_label_includes_pmid_and_truncates_long_title():
    label = article_label({"pmid": "123", "title": "x" * 100}, max_title_length=20)
    assert "PMID 123" in label
    assert "…" in label


def test_evidence_strength_is_cautious():
    assert evidence_strength(0.2) == "Strong match"
    assert evidence_strength(0.4) == "Good match"
    assert evidence_strength(0.8) == "Related"
    assert evidence_strength(None) == "Retrieved"

