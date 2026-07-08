# Multimodal Document Intelligence System

A RAG system for chatting with documents across many types and sources - text
PDFs, scanned pages, standalone images (typed or visual), invoices/forms, and
YouTube videos. Ask questions in natural language and get answers grounded in
whatever you fed in, with the sources each answer drew on.

---

## Highlights

- **Six input types, one Q&A core** - text PDFs, scanned PDFs, text images, visual/handwritten content, invoices/forms, and YouTube transcripts all flow into the same retrieval + answer pipeline.
- **Tiered OCR/Vision routing** - free local OCR (EasyOCR) for typed text; Gemini Vision for handwriting, charts, and structured extraction. The right tool per input, not one model forced to do everything.
- **Hybrid retrieval** - dense semantic search fused with BM25 keyword search, so exact tokens (SKUs, emails, codes) that embeddings miss are still found. Added only after an eval *measured* the gap.
- **Grounded answers with citations** - every answer lists the documents/pages it came from.
- **Conversational** - follow-up questions ("what is its total?") resolve against chat history before retrieval.
- **Evaluation-driven** - a test harness with probes decided which optimizations to build (hybrid) and which to skip (reranker), on measured evidence.
- **Two-tier, containerized** - a FastAPI service (all the RAG logic) behind a thin Streamlit client, runnable with one `docker compose up`.
- **Free to run** - Groq and Gemini free tiers, local embeddings and OCR; no paid infrastructure.

---

## Architecture

A two-tier system. A thin Streamlit UI talks over HTTP to a FastAPI service that
owns all the RAG logic - the pipelines, embeddings, vector store, and LLM
access. Either tier can be run, swapped, or deployed independently; the UI
imports no backend code.

```
Streamlit UI  ──HTTP / JSON──►  FastAPI service
(api_client)                     ├─ ingest · query · documents routers
                                 ├─ owns embeddings · ChromaDB · LLM clients
                                 └─ six pipelines → chunk → BGE-small embeddings
                                    → ChromaDB → MMR retrieval → LCEL chain
                                    → Groq gpt-oss-120b answer (+ sources)
```

---

## What it does

| Input type | Pipeline | Engine |
|---|---|---|
| Text PDF | text + tables | PyMuPDF + pdfplumber |
| Scanned PDF | OCR (typed text) | EasyOCR |
| Image (text) | OCR on a photo/screenshot of text | EasyOCR |
| Visual / Handwritten | description of charts, diagrams, handwriting; accepts images **and** PDFs | Gemini Vision |
| Invoice / Form | structured field extraction; accepts images **and** PDFs | Gemini Vision + `with_structured_output` |
| YouTube | auto-generated transcript | youtube-transcript-api |

All six converge on the same core: chunk → BGE-small embeddings → ChromaDB →
MMR retrieval → LCEL chain → Groq gpt-oss-120b answer.

**Retrieval, conversation & management features:**
- **Source attribution** - each answer lists the documents/pages it was grounded in.
- **Conversation memory** - follow-up questions ("what is its total?") resolve against the chat history before retrieval.
- **Hybrid retrieval** - dense semantic search fused with BM25 keyword search (reciprocal rank fusion), so exact tokens (SKUs, emails, codes) that embeddings alone miss are still found.
- **Per-document query scoping** - ask within one document (metadata filter) or across all.
- **Per-document delete** and **clear** - manage the store without rebuilding it.
- **Duplicate-ingestion guard** - a document already indexed is not silently added twice.
- **Evaluation suite** - context-recall and answer-correctness metrics over a controlled corpus, with probes that decide retrieval optimizations on measured evidence.

---

## Tech stack

| Layer | Tool |
|---|---|
| UI | Streamlit (HTTP client) |
| API | FastAPI + uvicorn |
| Orchestration | LangChain (LCEL) |
| Text extraction | PyMuPDF |
| Table extraction | pdfplumber |
| OCR | EasyOCR (CRAFT + CRNN) |
| Vision | Gemini 2.5 Flash |
| YouTube transcripts | youtube-transcript-api |
| Embeddings | BGE-small-en-v1.5 (local, 384-dim) |
| Vector store | ChromaDB (HNSW, cosine) |
| Retrieval | MMR (dense) + BM25 keyword, fused via reciprocal rank fusion; optional per-document metadata filter |
| LLM (text RAG) | Groq gpt-oss-120b |

---

## Setup

**Prerequisites:** either **Docker** (recommended - simplest), or **Python 3.12**
for a local install. Two free API keys are required (below).

**Get the code and install (local Python path):**
```bash
git clone https://github.com/<you>/multimodal-document-intelligence-system.git
cd multimodal-document-intelligence-system

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```
(For Docker you can skip the venv/pip step - the image installs everything.)

**API keys** - create a `.env` file at the project root:
```
GROQ_API_KEY=gsk_...           # https://console.groq.com/keys      (text answers)
GOOGLE_API_KEY=AIza...         # https://aistudio.google.com/apikey  (vision)
```
> Match the key **names exactly** (all caps, no spaces around `=`, no quotes) and
> save the file with **LF** line endings. Windows tolerates casing/format quirks;
> Linux containers do not - a mismatch like `GOOGLE_API_Key` silently reads as
> "not set" inside Docker.

---

## Running it

The backend and the UI run as two processes, both started from the project root:

```bash
# terminal 1 - the API
uvicorn backend.api.main:app --reload
#   interactive API docs at http://127.0.0.1:8000/docs

# terminal 2 - the UI
streamlit run frontend/streamlit_app.py
```

Point the UI at a non-local backend by setting `API_BASE_URL` (defaults to
`http://127.0.0.1:8000`). Terminal-only Q&A on a text PDF is available with
`python main.py` (expects `data/samples/sample.pdf`), which uses the RAG core
directly without the API.

First run downloads ~130 MB (BGE-small) and ~120 MB (EasyOCR), cached locally
thereafter. Groq and Gemini are API-based (no local model).

---

## Run with Docker

The API and UI ship as two containers from one image, wired together by Compose.
With Docker installed and a `.env` present at the project root:

```bash
docker compose up --build
#   UI  -> http://localhost:8501
#   API -> http://localhost:8000/docs
```

The UI reaches the API at `http://api:8000` (Compose service DNS), the API keys
are injected from `.env` at runtime (never baked into the image), and named
volumes persist the ChromaDB index, uploaded files, and the model caches - so
`docker compose down && docker compose up` keeps your data and doesn't
re-download models. First boot pulls ~250 MB of models, so the UI waits on a
healthcheck until the API is warm.

> Single-user demo setup: one uvicorn worker, no auth/HTTPS/reverse proxy, and a
> single shared image (the UI carries the backend deps it doesn't use). Splitting
> into separate API/UI images and adding a process manager would be the next step
> for real deployment.

---

## Using the app

Once the UI is open (`http://localhost:8501`), the flow is: **pick an input type → add the document → ask questions.**

### 1. Choose the right input type

The sidebar's "What kind of input?" selector routes your file to the right pipeline. Picking the correct one matters - each is tuned for a different input shape:

| Your input | Choose | What it does | Ask it |
|---|---|---|---|
| PDF with selectable text (reports, papers) | **Text PDF** | extracts text + tables | content questions |
| Scanned PDF / no selectable text | **Scanned PDF** | OCR (EasyOCR) | content questions |
| Photo/screenshot of **typed text** | **Image (text)** | OCR (EasyOCR) - extracts the literal text | content questions ("what does it say about X") |
| Chart, diagram, handwriting, or "**what is in this image?**" | **Visual / Handwritten** | Gemini Vision - *describes* the image | content **and** "what is this?" questions |
| Receipt, bill, form | **Invoice / Form** | Gemini Vision - extracts structured fields | "what's the total / vendor / date" |
| A YouTube video | **YouTube** | fetches the transcript | questions about what was said |

> **Important:** "Image (text)" stores the *text inside* the image, not a description of it - so "what is in the image?" will answer "I don't know." For that kind of question, or for charts/diagrams/handwriting, use **Visual / Handwritten**, which produces a description Gemini can answer from.

### 2. Add the document

For files: choose the file and click **Process**. For YouTube: paste the URL and click **Process video**. You'll get a confirmation with the number of chunks indexed. A document already in the store won't be added twice (you'll see an "already indexed" notice).

### 3. Ask questions

Type in the chat box. Every answer includes a collapsible **Sources** panel showing the documents/pages it drew on. **Follow-ups work** - after "what is this invoice about?" you can ask "what is its total?" and the reference resolves.

### 4. Scope, and manage

- **Ask about** (dropdown above the chat) - scope questions to one document, or "All documents". Scoping avoids interference when you have several documents loaded.
- **Manage** (sidebar) - see the chunk count, **delete** a single document, or **clear** the whole store.



```
backend/
  config/settings.py
  rag/
    embeddings.py  chunking.py  vectorstore.py    (+ list_documents, delete_document)
    retriever.py   chain.py     llm.py            (Groq for text, Gemini for vision)
  services/pipelines/
    text_pdf.py        PyMuPDF text + pdfplumber tables
    scanned.py         PyMuPDF rasterize + EasyOCR
    image_ocr.py       EasyOCR on a direct image upload
    image_vision.py    Gemini Vision description (images + PDFs)
    invoice.py         Gemini Vision structured extraction (images + PDFs)
    youtube.py         transcript fetch
    _vision_io.py      shared: file -> base64 image(s)  (DRY helper)
  api/
    main.py            FastAPI app + lifespan resource warm-up
    deps.py            cached resource singletons
    schemas.py         Pydantic request/response models
    routers/           query.py  documents.py  ingest.py
frontend/
  streamlit_app.py     thin UI client
  api_client.py        HTTP wrapper around the API
data/  samples/  uploads/(gitignored)  chroma_db/(gitignored)
main.py  evaluate.py  requirements.txt  README.md  .env(gitignored)
```

---

## Known limitations

Documented honestly; several are deliberate scope decisions.

- **Aggregation/counting over a whole document** is unreliable - RAG retrieves
  relevant passages, not the full document (measured: aggregation answer
  correctness 0/2 with retrieval recall 100%). The proper fix is table-QA /
  text-to-SQL, deliberately out of scope.
- **Handwriting / complex layout** route to Gemini Vision, not EasyOCR.
- **Conversation memory is single-session** - follow-ups work within a session,
  but chat history resets on reload; there is no long-term memory across sessions.
- **Source attribution is document/page level**, not inline per-claim `[1][2]` markers.
- **The API has no auth, rate limiting, or pagination** - it is built for local,
  single-user use.
- **YouTube transcripts** can be blocked from cloud IPs (works locally; needs a
  residential proxy on cloud VMs).
- **Vision will not assert the identity of a depicted person/character** - by
  design; it reads visible text instead.

---

## Design highlights

- **Two-tier decoupling** - the UI is a pure HTTP client; the FastAPI service is the single owner of the RAG logic and the ChromaDB, so clients and backend evolve independently.
- **Tiered OCR/Vision strategy** - EasyOCR for typed scans (free, local, unlimited); Gemini Vision for handwriting, structured extraction, and visual content. Right tool per input shape, not "which is better."
- **LLM factory** - `get_llm("text")` → Groq, `get_llm("vision")` → Gemini; the rest of the code is provider-agnostic.
- **Structured vs unstructured output** - invoices/forms get a Pydantic schema (queryable fields, with an `additional_details` catch-all so nothing is silently dropped); arbitrary images get a natural-language description.
- **Per-document scoping via pre-filtering** - the document filter is applied inside the vector search (Chroma `where`), so you always get k results from the right document.
- **Citations through chain composition** - the chain returns the answer *and* the retrieved documents (`RunnableParallel` + `RunnablePassthrough.assign`), so sources ride alongside the answer.
- **Conversation memory as query reformulation** - a history-aware step rewrites a follow-up into a standalone question before retrieval (`condense | qa`), fixing the retrieval bottleneck rather than stuffing history into the answer prompt.
- **Hybrid retrieval, parallel not sequential** - dense and BM25 search the same scoped pool independently and their ranked lists are fused with reciprocal rank fusion, so a keyword-only hit can recover a chunk dense missed. Added only after an eval probe measured the gap, and tuned (RRF constant) against the same eval.
- **ChromaDB over FAISS** - native metadata storage and filtering, persistence, and HNSW indexing without a separate server.
- **Document-as-universal-contract** - every pipeline emits the same `Document` shape, so new input types don't touch the downstream core.
- **Measured, not assumed** - retrieval optimizations and limitations (multi-document interference, since fixed via scoping; aggregation failure; the hybrid-vs-reranker decision) were settled by controlled evaluation, not guesswork.

---

## Evaluation

A small harness (`evaluate.py`) runs fixed cases against the real retrieval +
answer pipeline over a controlled, in-memory corpus, scoring two separate
metrics: **context recall** (was the supporting chunk retrieved?) and **answer
correctness** (did the final answer contain the expected fact?). It also carries
two **probes** that turn optimization questions into measurements - an
exact-token probe (does dense miss rare codes? → is hybrid search worth it?) and
a rank probe comparing recall@1 vs recall@k (is the supporting chunk already
top-ranked? → is a reranker worth it?). This is how hybrid search was justified
and the reranker was deferred.

---

## Future work

- **Containerization** - Docker + docker-compose to run the API and UI together.
- **Auto doc-type router** - heuristic detection instead of the manual selector.
- **Reranker** - a cross-encoder second stage, to be added only if evaluation shows it helps.
- **Multilingual** - BGE-M3 embeddings and multilingual OCR.
- **API hardening** - auth, rate limiting, pagination, versioning, and a test suite.