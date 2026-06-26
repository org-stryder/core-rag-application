# Wikipedia RAG App

An end-to-end Wikipedia retrieval-augmented generation app built in Python.

It loads a live Wikipedia article, ranks relevant passages locally, and asks a GitHub-hosted Foundry model to answer using only the selected context.

## Features

- Search and load a Wikipedia topic
- Chunk and rank article passages locally
- Query a GitHub-hosted Azure Foundry model through the OpenAI-compatible API
- Streamlit interface with a clean, focused reading layout

## Setup

1. Create a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and fill in your GitHub token and model settings.

## Run

```bash
streamlit run app.py
```

## Model configuration

The app uses these environment variables:

- `GITHUB_TOKEN`
- `GITHUB_MODELS_BASE_URL`
- `GITHUB_MODELS_CHAT_MODEL`

If you use a different hosted model name in GitHub Models or Foundry, update the model value in `.env`.