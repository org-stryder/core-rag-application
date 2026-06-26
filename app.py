import os

import streamlit as st

from rag import GitHubModelClient, WikipediaRagEngine


st.set_page_config(
    page_title="Wikipedia RAG",
    page_icon="📚",
    layout="wide",
)


CUSTOM_CSS = """
<style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(255, 198, 88, 0.18), transparent 28%),
            radial-gradient(circle at top right, rgba(57, 161, 255, 0.14), transparent 24%),
            linear-gradient(180deg, #f7f2ea 0%, #f4efe7 45%, #efe7db 100%);
        color: #1d1a17;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    h1, h2, h3 {
        font-family: "Iowan Old Style", "Baskerville", Georgia, serif;
        letter-spacing: -0.03em;
    }

    .hero-card {
        border: 1px solid rgba(56, 46, 32, 0.12);
        border-radius: 24px;
        padding: 1.4rem 1.5rem;
        background: rgba(255, 252, 246, 0.75);
        box-shadow: 0 18px 50px rgba(54, 41, 22, 0.08);
        backdrop-filter: blur(8px);
    }

    .metric-card {
        border: 1px solid rgba(56, 46, 32, 0.10);
        border-radius: 18px;
        padding: 1rem 1.1rem;
        background: rgba(255, 255, 255, 0.72);
    }

    .chunk-card {
        border: 1px solid rgba(56, 46, 32, 0.12);
        border-radius: 18px;
        padding: 1rem 1.1rem;
        background: rgba(255, 255, 255, 0.86);
    }

    .small-label {
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.72rem;
        color: rgba(29, 26, 23, 0.68);
        margin-bottom: 0.3rem;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def get_client() -> GitHubModelClient:
    return GitHubModelClient(
        api_key=st.session_state.get("api_key") or os.getenv("GITHUB_TOKEN", ""),
        base_url=st.session_state.get("base_url") or os.getenv("GITHUB_MODELS_BASE_URL", "https://models.inference.ai.azure.com"),
        chat_model=st.session_state.get("chat_model") or os.getenv("GITHUB_MODELS_CHAT_MODEL", "gpt-4.1-mini"),
    )


def init_state() -> None:
    defaults = {
        "topic": "Python (programming language)",
        "question": "Why is this topic important?",
        "api_key": os.getenv("GITHUB_TOKEN", ""),
        "base_url": os.getenv("GITHUB_MODELS_BASE_URL", "https://models.inference.ai.azure.com"),
        "chat_model": os.getenv("GITHUB_MODELS_CHAT_MODEL", "gpt-4.1-mini"),
        "article": None,
        "answer": None,
        "snippets": [],
        "error": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def render_header() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="small-label">Wikipedia Retrieval-Augmented Generation</div>
            <h1>Ask questions over live Wikipedia pages with a GitHub-hosted model</h1>
            <p>
                Fetch a Wikipedia article, rank the most relevant passages locally, and send the grounded
                context to your Azure Foundry model hosted through GitHub Models.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Connection")
        st.session_state["api_key"] = st.text_input(
            "GitHub token",
            value=st.session_state["api_key"],
            type="password",
            help="A token with access to GitHub Models.",
        )
        st.session_state["base_url"] = st.text_input(
            "Model base URL",
            value=st.session_state["base_url"],
            help="Defaults to the GitHub Models OpenAI-compatible endpoint.",
        )
        st.session_state["chat_model"] = st.text_input(
            "Chat model",
            value=st.session_state["chat_model"],
            help="Example: gpt-4.1-mini.",
        )
        st.caption("Tip: set these in .env for a smoother local run.")

        st.divider()
        st.header("Retrieval")
        st.session_state["top_k"] = st.slider("Top passages", 2, 8, int(st.session_state.get("top_k", 4)))
        st.session_state["chunk_size"] = st.slider("Chunk size (words)", 120, 320, int(st.session_state.get("chunk_size", 180)), step=20)


def load_article(engine: WikipediaRagEngine, topic: str) -> None:
    article = engine.load_article(topic)
    st.session_state["article"] = article
    st.session_state["answer"] = None
    st.session_state["snippets"] = []
    st.session_state["error"] = None


def answer_question(engine: WikipediaRagEngine, question: str) -> None:
    article = st.session_state.get("article")
    if article is None:
        st.session_state["error"] = "Load an article first."
        return

    result = engine.answer(
        article=article,
        question=question,
        top_k=int(st.session_state.get("top_k", 4)),
        chunk_size=int(st.session_state.get("chunk_size", 180)),
    )
    st.session_state["answer"] = result.answer
    st.session_state["snippets"] = result.snippets
    st.session_state["error"] = None


def render_metrics() -> None:
    article = st.session_state.get("article")
    cols = st.columns(3)
    values = [
        ("Article", article.title if article else "Not loaded"),
        ("Passages", str(len(article.chunks)) if article else "0"),
        ("Status", "Ready" if article else "Waiting for a topic"),
    ]
    for col, (label, value) in zip(cols, values):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="small-label">{label}</div><h3>{value}</h3></div>',
                unsafe_allow_html=True,
            )


def main() -> None:
    init_state()
    render_header()
    render_sidebar()

    engine = WikipediaRagEngine(get_client())

    st.write("")
    render_metrics()

    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.subheader("Explore a topic")
        st.session_state["topic"] = st.text_input("Wikipedia topic", value=st.session_state["topic"])
        load_pressed = st.button("Load Wikipedia article", type="primary")

        st.subheader("Ask a question")
        st.session_state["question"] = st.text_area("Question", value=st.session_state["question"], height=120)
        ask_pressed = st.button("Answer with grounded context")

        if load_pressed:
            try:
                load_article(engine, st.session_state["topic"])
            except Exception as exc:  # noqa: BLE001
                st.session_state["error"] = str(exc)

        if ask_pressed:
            try:
                if st.session_state.get("article") is None:
                    load_article(engine, st.session_state["topic"])
                answer_question(engine, st.session_state["question"])
            except Exception as exc:  # noqa: BLE001
                st.session_state["error"] = str(exc)

        if st.session_state.get("error"):
            st.error(st.session_state["error"])

        article = st.session_state.get("article")
        if article:
            st.subheader("Loaded article")
            st.markdown(
                f"""
                <div class="chunk-card">
                    <div class="small-label">{article.title}</div>
                    <p><strong>Source:</strong> <a href="{article.url}" target="_blank">Open on Wikipedia</a></p>
                    <p>{article.summary}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right:
        st.subheader("Answer")
        answer = st.session_state.get("answer")
        if answer:
            st.markdown(f"<div class=\"chunk-card\">{answer}</div>", unsafe_allow_html=True)
        else:
            st.info("Load an article and ask a question to generate an answer.")

        if st.session_state.get("snippets"):
            st.subheader("Grounding passages")
            for index, snippet in enumerate(st.session_state["snippets"], start=1):
                st.markdown(
                    f"""
                    <div class="chunk-card">
                        <div class="small-label">Passage {index}</div>
                        <p>{snippet}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()