# RAG PDF Assistant

A local retrieval-augmented generation (RAG) app for question-answering over PDFs. Upload one or more PDFs in the sidebar, ask a question, and the app retrieves the most relevant page-level snippets and uses them to ground the LLM's response. Runs entirely on your machine — no API keys, no data leaving the box.

## What's in this project

A modular Streamlit app with abstract base classes for each subsystem, making it easy to swap implementations:

| Module | What it does | Implementations |
|---|---|---|
| `parsers.py` | Splits a PDF into per-page text chunks | `pdfminer.six` |
| `encoders.py` | Converts text into dense vectors | `HuggingFaceEncoder` (sentence-transformers, mean / CLS pooling), `SillyEncoder` (letter-count toy) |
| `database.py` | Stores documents + embeddings, answers retrieval queries | `SimpleDatabase` (in-memory dot-product) |
| `generative.py` | Generates streamed responses | `LocalLLM` (Ollama-backed), `SillyLLM` (debug echo) |
| `app.py` | Streamlit UI: file upload, chat history, debug panel | — |

### Architecture

```
PDF ──► pdfminer ──► page chunks ──► sentence-transformers ──► vectors ──► in-memory DB
                                                                            │
                                                                            ▼
                            user question ──► encode ──► top-k retrieval ──► context
                                                                            │
                                                                            ▼
                                                              [system prompt | history | context | question]
                                                                            │
                                                                            ▼
                                                                Ollama (Mistral 7B) ─► streamed answer
```

### Key implementation details

- **Embeddings**: `sentence-transformers/all-mpnet-base-v2` (768-d). Mean-pooled over the masked attention output; CLS-pooling is also available as a flag.
- **Retrieval**: dot-product over normalized-ish (post-mean-pooled) embeddings, sorted, top-k returned as `{document_text: score}`.
- **Generation**: streaming through Ollama's `chat` endpoint; `st.write_stream` consumes the generator and updates the UI token-by-token.
- **Caching**: `@st.cache_resource` on encoder + LLM init, so model load happens once across all sessions instead of every page refresh.
- **Empty-DB fallback**: if no PDFs are uploaded, the app falls back to a generic system prompt and the model answers from its parametric memory only — useful for comparing "with RAG" vs. "without RAG" behavior.

## Running

### Prerequisites

You need Python 3.10+ **and** a running Ollama server with the Mistral model pulled.

```bash
# 1) Install Ollama
# Linux:
curl -fsSL https://ollama.com/install.sh | sh
# Mac:
brew install ollama
# Or download from https://ollama.com/download

# 2) Start the Ollama server (in its own terminal, or as a service)
ollama serve

# 3) Pull the Mistral model (~4.4 GB)
ollama pull mistral
```

### Install Python dependencies

```bash
pip install -r requirements.txt
```

### Launch the app

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (default `http://localhost:8501`).

### Using a GPU

Ollama uses GPU automatically when one is available. On a shared multi-GPU box where the default GPU is in use by something else, pin Ollama to a specific free device before starting it:

```bash
CUDA_VISIBLE_DEVICES=7 ollama serve
```

`ollama serve` probes every visible GPU at startup and falls back to CPU if probing times out, which on a busy multi-GPU host can drop generation speed from ~13 tokens/sec down to ~1 token/sec. Limiting visibility to a single free GPU usually fixes this.

### Swapping the model

`mistral` is the default but anything in the [Ollama library](https://ollama.com/library) works. Edit the `model_name` in `app.py`'s `get_llm()` and `ollama pull <new_model>`. Smaller models (`tinyllama`, `phi3:mini`, `gemma2:2b`) are faster on CPU.

## Layout

```
rag-pdf-assistant/
├── app.py            Streamlit UI + RAG orchestration
├── parsers.py        PDF → text chunks
├── encoders.py       text → vectors (HuggingFace)
├── database.py       in-memory vector store with dot-product retrieval
├── generative.py     Ollama-backed streaming generation
└── requirements.txt
```

## Why RAG vs. just asking the LLM

LLMs hallucinate, especially on niche technical topics. Mistral 7B without RAG, asked to explain a multi-linear algebra concept, will confidently produce mathematically nonsensical formulas. Given a relevant PDF snippet to ground on, the same model produces a correct, focused definition. RAG converts "answer from compressed training memory" into "summarize the retrieved source" — far less hallucination, and the user can verify the source.
