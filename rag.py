from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import sqrt
import os
import re
from typing import Iterable

import requests
from openai import OpenAI


WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+")
WIKIPEDIA_HEADERS = {
    "User-Agent": "WikipediaRAG/1.0 (https://github.com/yourusername/core-rag-application; contact: your-email@example.com)"
}


@dataclass(slots=True)
class WikipediaArticle:
    title: str
    summary: str
    url: str
    text: str
    chunks: list[str]


@dataclass(slots=True)
class RagResult:
    answer: str
    snippets: list[str]


class GitHubModelClient:
    def __init__(self, api_key: str, base_url: str, chat_model: str) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model.strip()
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key or "missing-token")

    def available(self) -> bool:
        return bool(self.api_key)

    def answer(self, question: str, context: str) -> str:
        if not self.available():
            return (
                "Set GITHUB_TOKEN to call the hosted model. "
                "The retrieval layer is ready, but model generation is disabled until a token is provided."
            )

        response = self.client.chat.completions.create(
            model=self.chat_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You answer questions using only the provided Wikipedia context. "
                        "If the context does not contain enough evidence, say so clearly. "
                        "Keep the answer concise, factual, and grounded."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content or "No answer returned by the model."


class WikipediaRagEngine:
    def __init__(self, client: GitHubModelClient) -> None:
        self.client = client

    def load_article(self, topic: str) -> WikipediaArticle:
        page_title, page_summary, page_text = self._fetch_wikipedia_article(topic)
        chunks = chunk_text(page_text)
        return WikipediaArticle(
            title=page_title,
            summary=page_summary,
            url=f"https://en.wikipedia.org/wiki/{page_title.replace(' ', '_')}",
            text=page_text,
            chunks=chunks,
        )

    def answer(self, article: WikipediaArticle, question: str, top_k: int = 4, chunk_size: int = 180) -> RagResult:
        chunks = chunk_text(article.text, max_words=chunk_size)
        ranked_chunks = rank_chunks(question, chunks)[:top_k]
        context = "\n\n".join(f"[{index + 1}] {chunk}" for index, chunk in enumerate(ranked_chunks))
        answer = self.client.answer(question=question, context=context)
        return RagResult(answer=answer, snippets=ranked_chunks)

    def _fetch_wikipedia_article(self, topic: str) -> tuple[str, str, str]:
        search_params = {
            "action": "query",
            "list": "search",
            "srsearch": topic,
            "format": "json",
            "utf8": "1",
            "srlimit": "1",
        }
        search_response = requests.get(WIKIPEDIA_API, params=search_params, headers=WIKIPEDIA_HEADERS, timeout=20)
        search_response.raise_for_status()
        search_data = search_response.json()
        search_results = search_data.get("query", {}).get("search", [])
        if not search_results:
            raise ValueError(f"No Wikipedia article found for '{topic}'.")

        page_title = search_results[0]["title"]
        extract_params = {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "exsectionformat": "plain",
            "titles": page_title,
            "format": "json",
            "utf8": "1",
            "redirects": "1",
        }
        extract_response = requests.get(WIKIPEDIA_API, params=extract_params, headers=WIKIPEDIA_HEADERS, timeout=20)
        extract_response.raise_for_status()
        extract_data = extract_response.json()
        pages = extract_data.get("query", {}).get("pages", {})
        page = next(iter(pages.values()))
        page_text = (page.get("extract") or "").strip()
        if not page_text:
            raise ValueError(f"Wikipedia returned an empty article for '{page_title}'.")

        summary = " ".join(page_text.split()[:80])
        return page_title, summary, page_text


def chunk_text(text: str, max_words: int = 180, overlap: int = 40) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    words = cleaned.split(" ")
    if len(words) <= max_words:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(max_words - overlap, 1)
    while start < len(words):
        chunk_words = words[start : start + max_words]
        chunks.append(" ".join(chunk_words))
        start += step
    return chunks


def rank_chunks(question: str, chunks: Iterable[str]) -> list[str]:
    question_terms = tokenize(question)
    if not question_terms:
        return list(chunks)

    chunk_terms = [tokenize(chunk) for chunk in chunks]
    doc_frequency: Counter[str] = Counter()
    for terms in chunk_terms:
        doc_frequency.update(set(terms))

    total_docs = max(len(chunk_terms), 1)
    query_vector = term_vector(question_terms)
    scored_chunks: list[tuple[float, str]] = []
    for chunk, terms in zip(chunks, chunk_terms, strict=False):
        score = cosine_similarity(
            query_vector,
            term_vector(terms, doc_frequency=doc_frequency, total_docs=total_docs),
        )
        scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored_chunks]


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def term_vector(
    tokens: Iterable[str],
    doc_frequency: Counter[str] | None = None,
    total_docs: int | None = None,
) -> dict[str, float]:
    counts = Counter(tokens)
    vector: dict[str, float] = {}
    token_total = sum(counts.values()) or 1
    for token, count in counts.items():
        weight = count / token_total
        if doc_frequency is not None and total_docs:
            weight *= 1.0 + (total_docs / max(doc_frequency.get(token, 1), 1))
        vector[token] = weight
    return vector


def cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0

    shared = set(left).intersection(right)
    numerator = sum(left[token] * right[token] for token in shared)
    left_norm = sqrt(sum(value * value for value in left.values()))
    right_norm = sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def build_default_client() -> GitHubModelClient:
    return GitHubModelClient(
        api_key=os.getenv("GITHUB_TOKEN", ""),
        base_url=os.getenv("GITHUB_MODELS_BASE_URL", "https://models.inference.ai.azure.com"),
        chat_model=os.getenv("GITHUB_MODELS_CHAT_MODEL", "gpt-4.1-mini"),
    )