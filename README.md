# PolicyGuide

**Search insurance policies, compare clauses side by side, and verify each answer against the original PDF.**

PolicyGuide uses retrieval-augmented generation (RAG) to answer questions about Indian health insurance. Search and comparison run on CPU without an API key. Optional Gemini explanations cite the retrieved passages.

**[Launch PolicyGuide](https://policyguide-ai.streamlit.app/)** · [Demo walkthrough](#try-the-demo) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Run locally](#run-locally) · [Code map](#code-map)

| Indexed collection | Retrieval | Verification |
|---|---|---|
| 5 documents, 238 pages, 1,881 searchable chunks | FAISS + BM25, rank fusion, MiniLM cross-encoder | Page citations, source excerpts, 14 automated tests |

## A clause split across two pages

> What is the waiting period for pre-existing diseases?

In **Easy Health**, page 24 introduces the exclusion and page 25 gives the duration. The app returns both pages together, so the reader can see the **36 months of continuous coverage** alongside the conditions that can affect it.

| Search stage | Result for this question |
|---|---|
| Semantic search alone | Found page 25 but missed the start of the clause in its top five results. |
| Hybrid search | Retrieved both pages, with page 24 in third place. |
| Final ranking and context recovery | Returned the clause spanning **pages 24–25 as the first result**. |

[Inspect the Easy Health PDF](data/documents/EasyHealth.pdf) · [Review the retrieval code](src/retrieval.py) · [See the test questions](data/questions.json)

## Try the demo

[Open the live app](https://policyguide-ai.streamlit.app/). Start with **Gemini explanations** off and **Show retrieval details** on. These examples use the bundled editions. Page numbers refer to the PDF viewer.

| Workspace | What to do | What to verify |
|---|---|---|
| **Ask a policy** | Select Easy Health and ask the question above. | Open the first excerpt. The page break is marked inside the clause. |
| **Compare two** | Select my:Optima Secure and Optima Restore. Ask “How long is the free look period?” | Check page 37 on the left and page 28 on the right. Each policy has its own citations. |
| **Search all** | Ask “What are the limits on cataract treatment?” | Find Arogya Sanjeevani on page 21. Check the percentage, monetary cap and per-eye condition together. |
| **Library** | Upload two public documents, review the extracted details and upload one again. | Both files are searchable. The duplicate is skipped even if renamed. |

Turn on **Gemini explanations** to compare the original passages with a generated answer. With **Multi-query search** enabled, try a follow-up such as “Does that also apply to renewals?” after the free-look question.

## Architecture

Each document has its own search indexes. The app selects the documents before retrieval, so a single-policy question stays inside that policy. Comparison runs the same question independently against two indexes.

### Document indexing

```mermaid
flowchart TD
    A[Bundled PDFs] --> C[Extract text and metadata]
    B[PDF, DOCX or TXT uploads] --> C
    C --> D[Parent passages with source references]
    D --> E[Child chunks linked to parents]
    E --> F[MiniLM embeddings]
    E --> G[BM25 keyword index]
    F --> H[FAISS vector index]
```

### Question answering

```mermaid
flowchart TD
    Q[Question and selected documents] --> F[Optional query expansion]
    F --> G[FAISS semantic search]
    F --> H[BM25 keyword search]
    G --> I[Reciprocal Rank Fusion]
    H --> I
    I --> J[Recover parents and nearby clauses]
    J --> K[Cross-encoder reranking and filtering]
    K --> L[Numbered source excerpts]
    L --> M[Show evidence]
    L --> N[Optional Gemini explanation]
    N --> O{Valid citation IDs?}
    O -->|Yes| P[Show findings with sources]
    O -->|No| M
```

### How a question moves through the system

1. **Index the document.** PDF text keeps its page numbers. The splitter creates parent passages of up to 1,300 characters and smaller children of up to 410 characters. Each child stores a link to its parent.
2. **Search two ways.** FAISS uses normalized MiniLM embeddings to find similar meanings. BM25 finds exact terms such as `Excl01`. Optional Gemini expansion adds up to two alternative queries. Local rules also recognize pre-existing diseases, free-look periods and cataract limits.
3. **Combine rankings.** Reciprocal Rank Fusion rewards chunks that appear near the top of multiple lists. It keeps up to 20 distinct child hits without requiring the two search methods to use the same score scale.
4. **Recover the clause.** The app replaces child hits with their parent passages. For supported clause types, it can add an exact match and join the following passage when the clause starts near a boundary.
5. **Rerank and filter.** A cross-encoder scores each question and passage together. The app applies a relevance threshold and keeps up to five excerpts per document within a 6,800-character budget. If none qualify, it reports insufficient evidence.
6. **Explain and verify.** Gemini can generate structured findings with numbered sources. The app checks that the cited IDs exist. In Search all, each finding must cite only one document. If validation fails or Gemini is unavailable, readers can inspect the retrieved evidence.

**Search all** ranks matching documents by their best passage score. For a Gemini summary, it takes one excerpt per document before taking additional excerpts, up to 16 total. Other matches remain available for manual review.

## Evaluation

The included development set contains **10 question–document pairs** across three topics. A hit means the annotated PDF page appears among the first five results. For a joined passage, the script scores its starting page.

| Retrieval method | Target page found in top five |
|---|---:|
| Dense search | 9 / 10 |
| Hybrid search | 10 / 10 |
| Final pipeline with clause recovery and reranking | 10 / 10 |

Hybrid retrieval recovered the one missed target page. The final stage moved that page from third to first in the Easy Health example. The overall hit count stayed the same.

The clause rules were tuned on these examples. This small check measures page retrieval only. It cannot establish performance on unseen questions or the factual accuracy of generated answers.

### Reproduce the results

Run these commands from the project root after installation.

```bash
python -m unittest discover -s tests -v
python scripts/evaluate.py
```

The test suite covers document loading, duplicate detection, persistence, page boundaries, policy scope, citation checks, API failure handling and Streamlit navigation. Automated Gemini tests use simulated responses. The evaluation script reads [the labeled questions](data/questions.json) and writes per-question rankings to `benchmark.json`.

## Run locally

Use **64-bit Python 3.12**. Clone the [repository](https://github.com/AtifMazhar-01/PolicyGuide) and open the project folder. If you already have the files, start in the folder containing `app.py`.

```bash
git clone https://github.com/AtifMazhar-01/PolicyGuide.git
cd PolicyGuide
```

### 1. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3.12 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies and launch

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed in the terminal, usually [localhost:8501](http://localhost:8501). If PowerShell blocks activation, use `venv\Scripts\python.exe` in place of `python` in both commands.

The repository includes the policy PDFs, local ONNX models and precomputed embeddings. If the assets are missing, run `python scripts/restore_assets.py` to fetch and verify them. To rebuild the bundled indexes, run `python scripts/build_index.py --force`.

### 3. Enable optional features

Copy `.env.example` to `.env` beside `app.py`. Set only the values you need, then restart Streamlit.

```dotenv
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.5-flash-lite
MIN_RERANK_SCORE=-3.0
POLICYGUIDE_LOCAL=0
```

| Setting | Purpose |
|---|---|
| `GEMINI_API_KEY` | Leave empty for local retrieval or add a key from [Google AI Studio](https://aistudio.google.com/apikey) for explanations. |
| `GEMINI_MODEL` | Choose a model ID available to your account. You can also change it in the sidebar. |
| `MIN_RERANK_SCORE` | Controls which passages survive filtering. The score is a raw model output. Raising the threshold can hide relevant evidence. |
| `POLICYGUIDE_LOCAL` | Defaults to `0` for session-only uploads. Set to `1` only on a trusted, single-user computer to enable SQLite persistence. |

Keep `.env` and `.streamlit/secrets.toml` out of Git.

## Uploads and privacy

- **File support.** Upload multiple searchable PDFs, DOCX files or UTF-8 TXT files, up to 15 MB each. Convert legacy DOC files to DOCX and run OCR on image-only PDFs first.
- **Metadata.** Local rules look for the insurer, policy title, Unique Identification Number (UIN), version and document type. Check the detected values against the original and edit them in **Review metadata**.
- **Session mode.** The five bundled documents are shared. Each visitor's uploads and chat history stay in their Streamlit session. Refreshing or ending the session can clear them.
- **Local persistence.** Saved originals, metadata, chunks and vectors are stored unencrypted in `~/.policyguide/library.sqlite3`. Use `POLICYGUIDE_HOME` to choose another directory. The Library supports download, metadata edits and deletion of saved uploads.
- **Gemini.** When enabled, questions, recent conversation and selected excerpts may be sent to Google. Use public documents and avoid personal medical or financial information. A shared API key consumes the owner's quota.

## Deploy on Streamlit Community Cloud

1. Push the project to GitHub. Confirm that `data/documents/`, `models/` and `vectorstore/` contain the expected assets.
2. Open [Streamlit Community Cloud](https://share.streamlit.io), create an app and select the repository, branch `main` and entry point `app.py`.
3. Choose Python 3.12. For generated explanations, add `GEMINI_API_KEY = "your-key"` in the app's **Secrets** settings. Leave `POLICYGUIDE_LOCAL` unset.
4. Deploy and check isolation with two independent browser sessions. Upload a public test file in one session. Only that session should list it in Library, Compare two and Search all.

## Code map

| Responsibility | Implementation |
|---|---|
| Streamlit interface, session scope and configuration | [app.py](app.py), [config.py](config.py) |
| Text extraction and parent–child splitting | [ingestion.py](src/ingestion.py), [chunking.py](src/chunking.py) |
| Uploads, metadata and SQLite persistence | [library.py](src/library.py) |
| Per-document indexes and ONNX inference | [indexing.py](src/indexing.py), [models.py](src/models.py) |
| Hybrid search, rank fusion and clause recovery | [retrieval.py](src/retrieval.py) |
| Cross-encoder scoring and context filtering | [reranking.py](src/reranking.py), [refinement.py](src/refinement.py) |
| Query expansion, answer generation and conversation memory | [rag_pipeline.py](src/rag_pipeline.py), [llm_client.py](llm_client.py), [memory.py](src/memory.py) |
| Reproducible checks | [Tests](tests/), [Evaluation script](scripts/evaluate.py) |

## Data, models and limitations

The app uses Streamlit for the interface, LangChain text splitters for chunking and ONNX Runtime for local model inference.

The [document catalog](data/catalog.json) contains four HDFC ERGO policy wordings and one critical illness endorsement. The endorsement must be read with the underlying policy. The [model manifest](data/models.json) records the quantized `all-MiniLM-L6-v2` embedding model and `ms-marco-MiniLM-L6-v2` cross-encoder, their sources and SHA-256 checksums.

This educational project builds on the Advanced RAG Capstone Part 2. See [sources and attribution](SOURCES.md) for the course components, document origins and model licenses.

PDF extraction can lose table structure. A valid citation ID does not guarantee that a generated sentence correctly interprets the passage. Verify the applicable edition, policy schedule and endorsements with the insurer before relying on a result. PolicyGuide does not determine eligibility or approve claims.
