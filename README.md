# MediAssist AI

MediAssist AI is an evidence-grounded healthcare research assistant for
intermittent fasting. It retrieves PubMed literature, stores article abstracts
in a persistent ChromaDB collection, retrieves relevant studies for a user's
question, and asks a Groq-hosted language model to synthesize only the supplied
evidence.

This is a research-support prototype, not a diagnostic tool or a replacement
for clinical judgment.

## Pipeline

```text
Search term
  -> NCBI PubMed ESearch (PMIDs, maximum 300)
  -> NCBI PubMed EFetch (title, abstract, journal, authors, date)
  -> MiniLM embeddings
  -> persistent ChromaDB collection
  -> similarity search for the user's query
  -> context + query prompt
  -> Groq chat completion
  -> answer with PMID citations and limitations
```

## Project structure

```text
src/medassist/
  pubmed.py       robust PubMed search, batching, parsing, and rate limiting
  vector_store.py Chroma collection creation, upsert, query, count, and delete
  rag.py          context construction, prompt template, and Groq generation
  ui_helpers.py   presentation-safe labels and retrieval match indicators
  cli.py          ingestion, retrieval inspection, and question-answering CLI
app.py            client-facing Streamlit interface
tests/            offline unit and integration tests
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Alternatively, install the project and its CLI in editable mode:

```powershell
pip install -e ".[test]"
```

Add `GROQ_API_KEY` to `.env`. Adding `NCBI_EMAIL` is recommended so NCBI can
identify the application. An NCBI API key is optional.

### Configuration

All settings are read from `.env` (see `.env.example`):

| Variable | Default | Used for |
|---|---|---|
| `GROQ_API_KEY` | none | Generated answers. Ingestion and retrieval work without it. |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | First-choice Groq model |
| `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-20b` | Used when Groq reports the first model is unavailable |
| `NCBI_EMAIL` | empty | Identifies the client to NCBI (recommended) |
| `NCBI_API_KEY` | empty | Optional; raises NCBI rate limits |
| `NCBI_TOOL` | `medassist_ai` | Tool name sent to NCBI |
| `CHROMA_PATH` | `./chroma_db` | Where the vector store is saved |
| `CHROMA_COLLECTION` | `intermittent_fasting_articles` | Chroma collection name |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model for articles and queries |

## Run the client interface

```powershell
streamlit run app.py
```

The sidebar searches PubMed and lets the user choose which articles to add to
the evidence library. The main workspace supports both retrieval-only evidence
review and Groq-generated synthesis. Retrieval-only mode remains usable when a
Groq key has not been configured.

For local development from the repository root:

```powershell
$env:PYTHONPATH = "$PWD\src"
```

## 1. Retrieve and ingest PubMed articles

The application enforces the assignment's maximum of 300 articles even if a
larger number is supplied.

```powershell
python -m medassist.cli ingest --max-results 100
```

Custom search:

```powershell
python -m medassist.cli ingest `
  --search '"intermittent fasting" AND (obesity OR "type 2 diabetes")' `
  --max-results 300
```

Ingestion uses PMID as the Chroma document ID, so running it again updates
existing records instead of creating duplicates.

## 2. Inspect retrieval without calling an LLM

```powershell
python -m medassist.cli retrieve "Does intermittent fasting improve HbA1c?" --top-k 5
```

## 3. Generate a RAG answer

```powershell
python -m medassist.cli ask "What does the evidence say about intermittent fasting for type 2 diabetes?" --top-k 5
```

The answer is instructed to:

- use only retrieved PubMed context;
- cite supporting PMIDs;
- report uncertainty and conflicting evidence;
- avoid presenting research summaries as individual medical advice.

## Groq model compatibility

The original assignment specifies Llama 3.3 through Groq. Groq deprecated
standard access to `llama-3.3-70b-versatile` in August 2026. The project keeps
that model as the assignment-compatible first choice, while
`GROQ_FALLBACK_MODEL` defaults to the currently supported
`openai/gpt-oss-20b`. Both values are configurable in `.env`.

## Tests

Tests use a deterministic local embedding function and a fake Groq client, so
they do not require network access or API credentials.

```powershell
$env:PYTHONPATH = "$PWD\src"
pytest -q
```

If a globally installed Pytest plugin is incompatible with your environment,
run the isolated project suite with
`$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'` before `pytest -q`.

