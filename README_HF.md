---
title: Medical RAG Chatbot
emoji: 🩺
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# Medical RAG Chatbot — Diabetic Retinopathy

A retrieval-augmented generation (RAG) chatbot that answers questions about
**diabetic retinopathy**, grounded in open-access research papers. It retrieves
relevant passages from a document collection and uses Llama 3.3 70B (via Groq)
to generate **source-cited** answers.

> ⚠️ **Research demo only — not medical advice.** Answers are generated from a
> limited document set and may be incomplete or wrong. Always consult a
> qualified ophthalmologist.

**Stack:** LangChain · ChromaDB · sentence-transformers (all-MiniLM-L6-v2) ·
Llama 3.3 70B on Groq · Gradio.

## Setup on this Space

This Space needs one secret to run:

- Go to **Settings → Variables and secrets → New secret**
- Name: `GROQ_API_KEY`  ·  Value: your free key from https://console.groq.com/keys

On first launch the app builds its vector store automatically (downloads the
source papers, embeds them, and stores them in ChromaDB), then serves the chat
UI. No manual build step is required.

## How it works

1. Source PDFs are split into overlapping chunks and embedded into vectors.
2. Each question is embedded and the most similar chunks are retrieved.
3. The chunks + question are sent to the LLM, which answers only from them and
   cites its sources.

Full project, code walkthrough, and a study guide are on GitHub:
https://github.com/BilalAhmadSami/Medical-RAG-Chatbot
