"""Client-facing Streamlit interface for MediAssist AI."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from medassist.pubmed import MAX_ARTICLES, PubMedRetriever  # noqa: E402
from medassist.rag import MediAssistRAG  # noqa: E402
from medassist.ui_helpers import article_label, evidence_strength  # noqa: E402
from medassist.vector_store import ChromaArticleStore, RetrievedArticle  # noqa: E402

load_dotenv()

st.set_page_config(
    page_title="MediAssist AI",
    page_icon="⚕",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root {
        --navy: #0d2c3f;
        --teal: #087f8c;
        --mint: #dff7f4;
        --paper: #f7fbfc;
        --ink: #173042;
      }
      .stApp {
        background:
          radial-gradient(circle at 85% 6%, rgba(52, 211, 153, .13), transparent 25rem),
          linear-gradient(180deg, #f9fcfd 0%, #f3f8fa 100%);
      }
      [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d2c3f 0%, #123e52 100%);
      }
      [data-testid="stSidebar"] * { color: #f5fbfc; }
      [data-testid="stSidebar"] input,
      [data-testid="stSidebar"] textarea {
        color: #173042 !important; background: #f7fbfc !important;
      }
      [data-testid="stSidebar"] [data-baseweb="input"] {
        background: #f7fbfc !important;
      }
      [data-testid="stSidebar"] .stButton button {
        width: 100%; border: 0; color: #0d2c3f;
        background: #8ce8dc; font-weight: 750;
      }
      [data-testid="stSidebar"] .stButton button * { color: #0d2c3f !important; }
      .hero {
        padding: 2.1rem 2.3rem;
        border-radius: 24px;
        color: white;
        background: linear-gradient(120deg, #0d2c3f 0%, #086f7d 75%, #08a092 100%);
        box-shadow: 0 18px 45px rgba(13, 44, 63, .18);
        margin-bottom: 1.4rem;
      }
      .hero-kicker {
        font-size: .78rem; letter-spacing: .16em; text-transform: uppercase;
        font-weight: 800; color: #9cf2e7; margin-bottom: .6rem;
      }
      .hero h1 { margin: 0; font-size: 2.35rem; line-height: 1.12; }
      .hero p { margin: .8rem 0 0; max-width: 760px; color: #dceff2; font-size: 1.03rem; }
      .section-label {
        color: #087f8c; text-transform: uppercase; letter-spacing: .12em;
        font-size: .74rem; font-weight: 800; margin-top: .35rem;
      }
      .evidence-note {
        border-left: 4px solid #08a092; background: #edfafa;
        padding: .8rem 1rem; border-radius: 0 12px 12px 0; color: #244656;
      }
      div[data-testid="stMetric"] {
        background: rgba(255,255,255,.78); border: 1px solid #d8e8ec;
        padding: .7rem 1rem; border-radius: 16px;
      }
      div[data-testid="stMetric"] * { color: #173042 !important; }
      .stTextInput input { border-radius: 12px; }
      .stFormSubmitButton button, main .stButton button[kind="primary"] {
        border: 0; border-radius: 12px; background: #087f8c; font-weight: 750;
      }
      footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_store() -> ChromaArticleStore:
    return ChromaArticleStore()


@st.cache_resource(show_spinner=False)
def get_pubmed_retriever() -> PubMedRetriever:
    return PubMedRetriever()


def render_article(article: dict, *, selected: bool = False) -> None:
    title = str(article.get("title", "Untitled article"))
    pmid = str(article.get("pmid", "Unknown"))
    journal = str(article.get("journal", "Unknown journal"))
    date = str(article.get("publication_date", "Unknown date"))
    authors = str(article.get("authors", "No authors listed"))
    abstract = str(article.get("abstract", "No abstract available"))
    url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

    with st.container(border=True):
        if selected:
            st.caption("SELECTED FOR INGESTION")
        st.markdown(f"#### {title}")
        st.caption(f"PMID {pmid} · {journal} · {date}")
        st.write(authors)
        with st.expander("Read abstract"):
            st.write(abstract)
        st.link_button("View on PubMed", url)


def render_evidence(item: RetrievedArticle, rank: int) -> None:
    title = str(item.metadata.get("title", "Untitled article"))
    journal = str(item.metadata.get("journal", "Unknown journal"))
    date = str(item.metadata.get("publication_date", "Unknown date"))
    url = str(item.metadata.get("pubmed_url", ""))
    strength = evidence_strength(item.distance)

    with st.container(border=True):
        left, right = st.columns([5, 1])
        with left:
            st.markdown(f"**{rank}. {title}**")
            st.caption(f"PMID {item.pmid} · {journal} · {date}")
        with right:
            st.markdown(f"**{strength}**")
        with st.expander("Retrieved passage"):
            st.write(item.document)
        if url:
            st.link_button("Open PubMed record", url)


store = get_store()

if "search_results" not in st.session_state:
    st.session_state.search_results = []
if "last_answer" not in st.session_state:
    st.session_state.last_answer = None

with st.sidebar:
    st.markdown("## MediAssist AI")
    st.caption("PUBMED EVIDENCE LIBRARY")
    st.markdown("Search peer-reviewed literature and add selected studies to the evidence base.")
    st.divider()

    search_term = st.text_area(
        "PubMed search",
        value='"intermittent fasting" AND (obesity OR "type 2 diabetes" OR metabolic)',
        height=105,
        help="PubMed Boolean search syntax is supported.",
    )
    max_results = st.number_input(
        "Maximum articles",
        min_value=1,
        max_value=MAX_ARTICLES,
        value=20,
        step=5,
        help="The pipeline enforces the assignment limit of 300 articles.",
    )

    if st.button("Search PubMed", type="primary", use_container_width=True):
        try:
            with st.status("Searching PubMed…", expanded=True) as status:
                retriever = get_pubmed_retriever()
                pmids = retriever.search_pubmed_articles(search_term, int(max_results))
                st.write(f"Found {len(pmids)} article identifiers.")
                articles = retriever.fetch_pubmed_abstracts(pmids)
                st.session_state.search_results = articles
                status.update(
                    label=f"Loaded {len(articles)} PubMed articles",
                    state="complete",
                    expanded=False,
                )
        except Exception as exc:  # Streamlit should show a recoverable client message.
            st.error(f"PubMed search failed: {exc}")

    results = st.session_state.search_results
    if results:
        st.markdown("### Select articles")
        options = {article_label(article): article for article in results}
        selected_labels = st.multiselect(
            "Documents to add",
            options=list(options),
            default=list(options),
            label_visibility="collapsed",
        )
        if st.button("Add selected articles", use_container_width=True):
            selected_articles = [options[label] for label in selected_labels]
            if not selected_articles:
                st.warning("Select at least one article.")
            else:
                try:
                    with st.spinner("Creating embeddings and updating the evidence library…"):
                        ingested = store.ingest_articles(selected_articles)
                    st.success(f"Added or updated {ingested} articles.")
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

    st.divider()
    st.metric("Articles in evidence library", store.count())
    api_ready = bool(os.getenv("GROQ_API_KEY"))
    st.caption("Groq generation ready" if api_ready else "Retrieval ready · Groq key not configured")

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Clinical evidence, without the literature overload</div>
      <h1>Intermittent fasting research assistant</h1>
      <p>Search PubMed, curate a focused evidence library, and ask questions grounded in the studies you selected.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

metric_a, metric_b, metric_c = st.columns(3)
metric_a.metric("Evidence library", f"{store.count()} articles")
metric_b.metric("Source", "PubMed")
metric_c.metric("Article cap", "300")

ask_tab, library_tab = st.tabs(["Ask the evidence", "Review search results"])

with ask_tab:
    st.markdown('<div class="section-label">Evidence workspace</div>', unsafe_allow_html=True)
    st.subheader("What would you like to understand?")
    st.markdown(
        '<div class="evidence-note">Answers are grounded only in the current PubMed evidence library and should support—not replace—clinical judgment.</div>',
        unsafe_allow_html=True,
    )
    with st.form("question_form"):
        question = st.text_input(
            "Research question",
            placeholder="For example: Does intermittent fasting improve glycemic control in adults with type 2 diabetes?",
        )
        col_a, col_b = st.columns([1, 3])
        with col_a:
            top_k = st.slider("Studies to retrieve", 1, 10, 5)
        with col_b:
            retrieval_only = st.toggle(
                "Evidence search only",
                value=not bool(os.getenv("GROQ_API_KEY")),
                help="Show matching studies without asking Groq to synthesize an answer.",
            )
        submitted = st.form_submit_button("Analyze evidence", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Enter a research question first.")
        elif store.count() == 0:
            st.warning("The evidence library is empty. Search PubMed and ingest articles from the sidebar.")
        else:
            try:
                if retrieval_only:
                    with st.spinner("Finding the most relevant studies…"):
                        documents = store.query(question, n_results=top_k)
                    st.session_state.last_answer = {
                        "answer": None,
                        "model": "retrieval-only",
                        "documents": documents,
                    }
                else:
                    if not os.getenv("GROQ_API_KEY"):
                        st.error("GROQ_API_KEY is not configured. Enable Evidence search only or add the key to .env.")
                        st.stop()
                    with st.spinner("Reviewing the selected PubMed evidence…"):
                        response = MediAssistRAG(store).answer(question, n_results=top_k)
                    st.session_state.last_answer = {
                        "answer": response.answer,
                        "model": response.model,
                        "documents": response.retrieved_documents,
                    }
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")

    result = st.session_state.last_answer
    if result:
        if result["answer"]:
            st.markdown("### Evidence summary")
            with st.container(border=True):
                st.markdown(result["answer"])
                st.caption(f"Generated with {result['model']}")
        else:
            st.info("Retrieval-only mode is active. Review the matched studies below.")

        st.markdown("### Supporting studies")
        for rank, item in enumerate(result["documents"], start=1):
            render_evidence(item, rank)

with library_tab:
    st.markdown('<div class="section-label">Latest PubMed search</div>', unsafe_allow_html=True)
    if not st.session_state.search_results:
        st.info("Use the sidebar to search PubMed. Results will appear here before you ingest them.")
    else:
        st.subheader(f"{len(st.session_state.search_results)} articles found")
        for article in st.session_state.search_results:
            render_article(article)

st.divider()
st.caption(
    "MediAssist AI summarizes selected research literature. It does not diagnose, prescribe, or replace professional medical judgment."
)

