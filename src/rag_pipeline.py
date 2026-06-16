"""Step 4 — The RAG pipeline (the "generation" half).

At query time:
    1. Embed the user's question (same model used for ingestion)
    2. Retrieve the top-k most similar chunks from ChromaDB
    3. Build a prompt: system rules + retrieved context + the question
    4. Ask Groq's Llama 3.3 70B to answer ONLY from the context, with citations
    5. Return the answer plus the source chunks used

This module exposes a `RAGChatbot` class used by the Gradio app.
"""
from __future__ import annotations

from dataclasses import dataclass

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from src.config import (
    CHROMA_DIR, EMBED_MODEL, COLLECTION_NAME, TOP_K,
    LLM_MODEL, LLM_TEMPERATURE, GROQ_API_KEY,
)

# The system prompt is where we *force grounding*: the model must only use the
# retrieved context, must say when it doesn't know, and must cite sources.
SYSTEM_PROMPT = """You are a careful medical information assistant answering \
questions about diabetic retinopathy and related eye/diabetes topics.

Rules:
- Answer ONLY using the context provided below. Do not use outside knowledge.
- If the context does not contain the answer, say: "I don't have enough \
information in the provided documents to answer that."
- Be concise and precise. Use plain clinical language.
- Cite the source document(s) you used, e.g. [Source: filename.pdf, p.3].
- End every answer with this exact line:
  "Disclaimer: This is an AI research demo, not medical advice. Consult a \
qualified ophthalmologist."

Context:
{context}
"""

USER_PROMPT = "Question: {question}"


@dataclass
class RAGResponse:
    answer: str
    sources: list[Document]


class RAGChatbot:
    """Loads the vector store + LLM once, then answers questions."""

    def __init__(self) -> None:
        if not CHROMA_DIR.exists():
            raise FileNotFoundError(
                f"No vector store at {CHROMA_DIR}. Run `python -m src.ingest` first."
            )
        if not GROQ_API_KEY:
            raise EnvironmentError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your "
                "free key from https://console.groq.com/keys"
            )

        # Embeddings MUST match the model used during ingestion.
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        self.store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(CHROMA_DIR),
            embedding_function=self.embeddings,
        )
        self.retriever = self.store.as_retriever(search_kwargs={"k": TOP_K})

        self.llm = ChatGroq(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            api_key=GROQ_API_KEY,
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_PROMPT), ("human", USER_PROMPT)]
        )

    @staticmethod
    def _format_context(docs: list[Document]) -> str:
        """Turn retrieved chunks into a numbered context block with labels."""
        blocks = []
        for i, d in enumerate(docs, 1):
            src = d.metadata.get("source", "unknown")
            page = d.metadata.get("page", "?")
            blocks.append(f"[{i}] (Source: {src}, p.{page})\n{d.page_content}")
        return "\n\n".join(blocks)

    def ask(self, question: str) -> RAGResponse:
        """Answer one question with retrieval-augmented generation."""
        docs = self.retriever.invoke(question)
        context = self._format_context(docs)
        messages = self.prompt.format_messages(context=context, question=question)
        answer = self.llm.invoke(messages).content
        return RAGResponse(answer=answer, sources=docs)


if __name__ == "__main__":
    # Quick command-line test (requires a built vector store + GROQ_API_KEY).
    bot = RAGChatbot()
    q = "What is diabetic retinopathy and how is its severity graded?"
    print(f"Q: {q}\n")
    resp = bot.ask(q)
    print(resp.answer)
    print("\n--- Sources ---")
    for d in resp.sources:
        print(f"  {d.metadata.get('source')} p.{d.metadata.get('page')}")
