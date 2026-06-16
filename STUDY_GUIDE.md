# Medical RAG Chatbot — Study Guide

A complete walkthrough of the project and the ideas behind it, written for
someone who already knows deep learning and computer vision but is new to
LLMs and NLP. It connects new concepts to things you have already built
(especially your **Content-Based Image Retrieval** and **vision transformer**
projects).

**Contents**
1. The problem RAG solves
2. The big picture (two phases)
3. Embeddings — the key idea
4. Vector databases & similarity search
5. Chunking
6. Retrieval
7. Generation (the LLM step)
8. The libraries, one by one
9. Code walkthrough, file by file
10. Design choices & trade-offs
11. Interview questions & strong answers
12. Glossary

---

## 1. The problem RAG solves

A large language model (LLM) like Llama 3.3 is a next-token predictor trained
on a huge text corpus. It is powerful but has three problems for a medical Q&A
tool:

1. **Hallucination** — it can produce fluent, confident, *wrong* answers,
   because it generates plausible text rather than looking facts up.
2. **No private or current knowledge** — it only knows what was in its training
   data. It has never seen *your* clinical PDFs, and it has a knowledge cutoff.
3. **No provenance** — a plain LLM can't tell you *where* an answer came from,
   which is unacceptable in medicine.

**Retrieval-Augmented Generation (RAG)** fixes all three by giving the model
the relevant source text *at question time* and instructing it to answer only
from that text, with citations. You are turning an "answer from memory" system
into an "open-book exam" system.

> Analogy: a closed-book exam (plain LLM) vs an open-book exam where you are
> handed exactly the right pages before answering (RAG).

---

## 2. The big picture (two phases)

RAG has an **offline** phase you run once, and an **online** phase that runs per
question.

```
OFFLINE  (ingestion — run once, or when documents change)
   PDFs ──▶ split into chunks ──▶ embed each chunk ──▶ store vectors in ChromaDB

ONLINE   (per user question)
   question ──▶ embed ──▶ find nearest chunks in ChromaDB ──▶
                          (chunks + question) ──▶ LLM ──▶ cited answer
```

The crucial insight: **both documents and questions are turned into vectors
with the *same* embedding model**, so "find relevant text" becomes "find
nearby vectors" — a geometry problem.

---

## 3. Embeddings — the key idea

An **embedding** is a fixed-length vector of numbers that represents the
*meaning* of a piece of text. Texts with similar meaning get vectors that are
close together in space; unrelated texts get distant vectors.

**You already know this idea.** In your vision projects:
- An EfficientNet/Swin backbone turns an *image* into a feature vector before
  the final classifier.
- In **Content-Based Image Retrieval (CBIR)** you represented each image as a
  descriptor (colour histogram, edge histogram, PCA eigenspace projection) and
  then found similar images by **distance** in that descriptor space.

Text embeddings are exactly the same move, but:
- the input is **text** instead of an image,
- the descriptor is **learned by a transformer** (`all-MiniLM-L6-v2`) instead of
  hand-crafted like a colour histogram,
- the output is a 384-dimensional vector.

So RAG retrieval *is* your CBIR project, generalised: replace hand-crafted image
descriptors with learned text embeddings, and replace MSRC images with text
chunks. The "retrieve nearest neighbours by distance" machinery is identical.

**Why MiniLM?** It is small (~22M params), runs on CPU, is free, and produces
good general-purpose sentence embeddings. The "384" is its embedding dimension.

**Critical rule:** you must embed your documents and your questions with the
*same* model. Mixing models means the vectors live in different spaces and
distances are meaningless — like comparing a colour histogram to an edge
histogram.

---

## 4. Vector databases & similarity search

A **vector database** stores embeddings and answers the question: "given this
query vector, which stored vectors are nearest?" — fast, even over millions of
vectors.

**Distance / similarity metrics** (you used these in CBIR too):
- **Cosine similarity** — angle between vectors; the standard for text. Ignores
  magnitude, focuses on direction (meaning).
- **Euclidean (L2) distance** — straight-line distance.
- (You used **Mahalanobis** distance in CBIR — same family of ideas.)

**ChromaDB** is the vector database here. It:
- stores each chunk's vector plus its text and metadata (source file, page),
- persists to disk so you don't re-embed every run,
- does the nearest-neighbour search at query time.

For large datasets, exact nearest-neighbour is slow, so vector DBs use
**Approximate Nearest Neighbour (ANN)** indexes (e.g. HNSW) — trading a tiny bit
of accuracy for big speed. (FAISS, the alternative in the briefing, is a library
focused purely on this ANN search.)

---

## 5. Chunking

LLMs and embedding models have a maximum input length, and — more importantly —
retrieval works best on **small, focused passages**. If you embed a whole
20-page PDF as one vector, that vector is a blurry average of many topics and
retrieves poorly. So you **split documents into chunks**.

Two parameters:
- **chunk size** (~512 tokens here) — how big each piece is. Too big = unfocused
  retrieval and wasted context; too small = passages lose context and meaning.
- **chunk overlap** (~50 tokens) — consecutive chunks share some text so an idea
  that straddles a boundary isn't cut in half. Without overlap, a sentence
  defining "proliferative DR" could be split, and neither chunk would be
  retrievable for that concept.

We use a **RecursiveCharacterTextSplitter**: it tries to split on paragraph
breaks first, then line breaks, then sentences, then spaces — so chunks fall on
natural boundaries instead of mid-word.

> token ≈ ¾ of a word on average. We approximate in characters (~4 chars/token),
> so 512 tokens ≈ 2000 characters, which is what `config.py` uses.

---

## 6. Retrieval

At query time:
1. Embed the user's question with the same MiniLM model.
2. Ask ChromaDB for the **top-k** nearest chunks (here `k=4`).
3. Those 4 chunks become the "context" handed to the LLM.

`k` is a trade-off: too small risks missing the relevant passage; too large adds
noise and cost, and can dilute the answer. 3–6 is typical.

This step is **pure retrieval** — no LLM yet. If retrieval fails (the right chunk
isn't in the top-k), the LLM cannot recover, because it only sees what it's
given. **Retrieval quality is usually the bottleneck in RAG**, which is why
people improve embeddings, chunking, and add re-ranking.

---

## 7. Generation (the LLM step)

Now we build a **prompt** with three parts:
- a **system prompt** — the rules: "answer only from the context, say when you
  don't know, cite sources, add a disclaimer";
- the **context** — the retrieved chunks, labelled with their sources;
- the **question**.

The LLM (Llama 3.3 70B, served by Groq) reads all of this and generates the
answer. Because we instruct it to use only the provided context and we set a low
**temperature** (0.1 = more deterministic, less "creative"), it stays grounded.

**Prompt engineering** is doing real work here: the instruction to cite sources
and to refuse when the context is insufficient is what makes the output
trustworthy. The model still *can* disobey — that's a known RAG limitation — so
you also surface the raw sources in the UI for the user to verify.

**Why Groq?** Groq runs open models (Llama 3.3 70B) on custom hardware extremely
fast, with a generous free tier. You get a 70B-parameter model's quality without
a GPU or a bill — ideal for a portfolio demo. The model is *hosted*; you call it
over an API with your key.

---

## 8. The libraries, one by one

| Library | Role | Mental model |
|---------|------|--------------|
| **LangChain** | Orchestration glue | The "plumbing" that connects loaders → splitter → embeddings → vector store → LLM with a consistent interface. Saves you writing boilerplate. |
| **sentence-transformers** | Embedding model | Turns text into vectors. `all-MiniLM-L6-v2` is the specific model. Same family as the transformers you used in vision. |
| **ChromaDB** | Vector database | Stores vectors + text + metadata; does nearest-neighbour search; persists to disk. |
| **Groq (via langchain-groq)** | LLM provider | Hosted Llama 3.3 70B you call over an API. The "brain" that writes the answer. |
| **pypdf** | PDF parsing | Extracts raw text from PDF pages. |
| **Gradio** | UI | Turns a Python function into a web chat interface in a few lines. You know this from your DR Grading demo. |
| **python-dotenv** | Config | Loads secrets (your API key) from a `.env` file so they're never hardcoded. |

**Why LangChain at all?** You *could* write RAG with no framework (call
sentence-transformers, then chromadb, then the Groq SDK yourself). LangChain
gives you standard interfaces (`Document`, `Retriever`, `Embeddings`,
`ChatModel`) so components are swappable — change ChromaDB to FAISS, or Groq to
Gemini, by swapping one class. It is also the framework employers name in job
posts, which is why the briefing chose it.

---

## 9. Code walkthrough, file by file

### `src/config.py` — the control panel
Holds every setting (paths, chunk size, model names, `k`, temperature) and loads
your API key from `.env`. Everything else imports from here, so experiments are
one-line changes. *Concept:* separation of configuration from logic.

### `src/download_sources.py` — get documents
Downloads open-access diabetic-retinopathy papers from arXiv into `data/`.
arXiv PDFs are free and copyright-clear, so they're safe for a public repo
(your briefing forbids pushing university material). Any URL that fails is
skipped, so one bad link doesn't crash the run.

### `src/ingest.py` — build the knowledge base (offline phase)
Three functions mirroring Section 2:
- `load_documents()` — reads every PDF page by page with `PyPDFLoader`, tagging
  each page with its filename for later citation.
- `split_documents()` — applies the `RecursiveCharacterTextSplitter` (Section 5).
- `build_vector_store()` — embeds chunks with MiniLM and writes them to ChromaDB
  on disk. Run once; re-run when documents change.

### `src/rag_pipeline.py` — answer questions (online phase)
A `RAGChatbot` class that loads the vector store + LLM once, then `.ask()`
handles each question: retrieve top-k → format context with source labels →
fill the prompt template → call Groq → return the answer plus the source chunks.
The **system prompt** here is where grounding and citation rules live.

### `app.py` — the interface
A Gradio `ChatInterface` that calls `RAGChatbot.ask()` and appends the source
list under each answer. Shows the medical disclaimer prominently. It's also the
entry point HuggingFace Spaces uses, so deployment needs no code change. It
loads the pipeline once and shows a friendly message if the key or database is
missing.

---

## 10. Design choices & trade-offs

| Choice | Why | Alternative & when to switch |
|--------|-----|------------------------------|
| ChromaDB | Simplest persistent vector DB for beginners | FAISS (faster, library-style); Pinecone (managed cloud) for scale |
| MiniLM embeddings | Free, CPU, good general quality | A biomedical embedding model (e.g. BioBERT-based) for better domain recall |
| Groq Llama 3.3 70B | Free, fast, strong | Gemini (multimodal), GPT-4o (quality), local Ollama (offline/private) |
| `k = 4`, chunk 512/50 | Sensible defaults | Tune via retrieval evaluation |
| LangChain | Industry-standard, swappable parts | LlamaIndex; or no framework for full control |
| temperature 0.1 | Factual, stable medical answers | Higher for creative tasks (not here) |

---

## 11. Interview questions & strong answers

**Q: What is RAG and why use it?**
Retrieval-Augmented Generation grounds an LLM's answer in retrieved documents.
It reduces hallucination, lets the model use private/current knowledge it was
never trained on, and provides source citations. I built one over clinical DR
papers: embed documents into a vector store, retrieve the top-k relevant chunks
per question, and have the LLM answer only from them with citations.

**Q: What's an embedding, and which model did you use?**
A learned fixed-length vector capturing meaning; similar texts → nearby vectors.
I used `all-MiniLM-L6-v2` (384-dim, CPU-friendly, free). It's the same idea as
the feature vectors in my vision work — here for text, and used for
nearest-neighbour retrieval, much like my Content-Based Image Retrieval project
but with learned text descriptors.

**Q: How does the vector search work?**
Documents and the query are embedded with the same model; the vector DB
(ChromaDB) finds nearest vectors by cosine similarity, using an ANN index for
speed at scale.

**Q: Why chunk, and how did you choose the size?**
Whole documents make blurry, unfocused embeddings and exceed context limits.
I split into ~512-token chunks with 50-token overlap so passages are focused but
ideas aren't cut across boundaries, splitting on natural separators.

**Q: How do you stop hallucination / ensure trust?**
A strict system prompt ("answer only from context, say when unsure, cite
sources"), low temperature, and surfacing the raw source chunks in the UI so
users can verify. Plus a medical disclaimer. I'm honest that the model can still
err — that's why provenance matters.

**Q: What would you improve?**
Add a re-ranker after retrieval, use a biomedical embedding model, evaluate
retrieval (recall@k) and answer faithfulness, expand the document set, and add
caching.

**Q: RAG vs fine-tuning — when each?**
RAG injects *knowledge* at query time (easy to update, cite-able, cheap).
Fine-tuning changes *behaviour/style* and bakes in patterns, but is costlier and
not cite-able. For a factual, source-grounded medical Q&A, RAG is the right
tool. (My next project fine-tunes a model with QLoRA, so I can contrast them.)

---

## 12. Glossary

- **LLM** — large language model; a transformer that predicts the next token.
- **Token** — a sub-word unit of text (~¾ word).
- **Embedding** — vector representing meaning of text.
- **Vector database** — stores embeddings, does nearest-neighbour search.
- **Cosine similarity** — closeness of two vectors by angle.
- **ANN (HNSW)** — approximate nearest-neighbour index for fast search at scale.
- **Chunk** — a small piece of a document that gets embedded and retrieved.
- **Top-k retrieval** — fetching the k most similar chunks.
- **Context window** — max tokens an LLM can read at once.
- **Prompt** — the full input to the LLM (system rules + context + question).
- **Temperature** — randomness of LLM output; low = factual, high = creative.
- **Grounding** — forcing answers to come from provided sources.
- **Hallucination** — fluent but false LLM output.
- **RAG** — Retrieval-Augmented Generation.
- **Provenance / citation** — saying which source an answer came from.
```
```
*Pairs with the project in this folder. Read alongside the code in `src/`.*
