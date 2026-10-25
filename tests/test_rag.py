from types import SimpleNamespace

from medassist.rag import MediAssistRAG, create_prompt
from medassist.vector_store import ChromaArticleStore

from conftest import DeterministicEmbedding


class FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content="Evidence is mixed [PMID: 10].")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=FakeCompletions())


def test_prompt_contains_context_and_query():
    prompt = create_prompt("PMID: 10 evidence", "Does fasting help?")
    assert "PMID: 10 evidence" in prompt
    assert "Does fasting help?" in prompt


def test_rag_retrieves_before_generation(tmp_path):
    store = ChromaArticleStore(
        tmp_path / "chroma",
        "rag_articles",
        embedding_function=DeterministicEmbedding(),
    )
    store.ingest_articles([{
        "pmid": "10",
        "title": "Intermittent fasting trial",
        "abstract": "The trial measured weight and glucose outcomes.",
        "journal": "Medical Journal",
        "authors": "Test Author",
        "publication_date": "2025",
    }])
    client = FakeClient()
    response = MediAssistRAG(store, client=client, model="test-model").answer(
        "What were the glucose outcomes?", n_results=1
    )
    assert response.model == "test-model"
    assert response.sources[0]["pmid"] == "10"
    assert "PMID: 10" in client.chat.completions.calls[0]["messages"][1]["content"]

