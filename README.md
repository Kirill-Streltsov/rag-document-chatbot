# RAG Document Chatbot

A small app to chat with a PDF. You upload a document, it builds a search index
over the text, and you can ask questions about it. Answers come only from the
document and show which pages they came from.

Live demo: https://rag-document-chatbot-ltqqdpapp2wjxmxfkhsvyvz.streamlit.app

I built this to learn how retrieval-augmented generation (RAG) works end to end:
chunking, embeddings, a vector store, and prompting an LLM with the retrieved
context.

## What it does

- Reads a PDF and splits it into overlapping chunks.
- Embeds the chunks and stores them in a FAISS index.
- For each question, finds the most relevant chunks and passes them to the LLM.
- If the answer is not in the document, it says so instead of making something up.
- Handles follow-ups like "and in 2023?": with chat history, the question is
  first rewritten into a standalone one, and that is what gets searched for.

```mermaid
flowchart LR
    PDF --> Chunks --> Embed --> FAISS
    Question --> Retrieve
    FAISS --> Retrieve --> Prompt --> LLM --> Answer
```

By default it runs for free: embeddings run locally (`multilingual-e5-small`
via sentence-transformers, so documents and questions can be in English,
German, Russian and ~90 other languages) and
the LLM is `gpt-oss-20b` on Groq's free tier. It can also use the same model
through Hugging Face Inference Providers, but the free monthly credit there is
small and requests fail with `402 Payment Required` once it is used up, so Groq
is the default whenever `GROQ_API_KEY` is set. You can switch to OpenAI from the
sidebar if you have a key.

Settings (models, chunking, top-k) are read from environment variables, a local
`.env` file or the Streamlit secrets; see `.env.example`. The sidebar starts
from those values.

## Run it locally

```bash
git clone https://github.com/Kirill-Streltsov/rag-document-chatbot.git
cd rag-document-chatbot

python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# free key for the hosted LLM: https://console.groq.com/keys
export GROQ_API_KEY=gsk_xxxxxxxx

streamlit run app.py
```

Then open http://localhost:8501, upload a PDF (there is a sample one in
`sample_docs/`), click "Build index" and start asking.

With Docker:

```bash
docker build -t rag-chatbot .
docker run -p 8501:8501 -e GROQ_API_KEY=gsk_xxxxxxxx rag-chatbot
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use fake models, so they run without any API keys.

## Layout

```
app.py            Streamlit UI
ragchat/          the pipeline: config, ingest, embeddings, llm, chain
scripts/          sample PDF generator + a small retrieval experiment
tests/            unit tests
```

There are some notes on how I picked the chunk size and number of retrieved
chunks in `docs/EXPERIMENTS.md`.

## Limitations

- Text only: pypdf reads the PDF's text layer, so scanned PDFs (images) are
  rejected with a message; there is no OCR. Tables come out as plain text.
- The index lives in the browser session and is rebuilt after a reload.
- Retrieval is purely semantic. Exact codes or rare names can be missed; a
  keyword (BM25) leg or a reranker would help.
- The "answer only from the document" rule is enforced by the prompt, not
  checked afterwards, and the retrieval benchmark covers two small documents.
- The free Groq tier is rate-limited per minute and per day, so a burst of
  questions can briefly get a "try again" message.
- Overview questions ("list every project in the document") are hard for
  RAG: only the 4 most similar chunks reach the LLM, so an answer that is
  spread over many pages comes back incomplete. Raise k in the sidebar for those.
