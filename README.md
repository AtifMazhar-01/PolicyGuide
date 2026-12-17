# PolicyGuide
A local-first insurance document assistant built from the supplied Advanced RAG Capstone Part 2. Search one policy, compare two independently or search your whole library with source evidence. This is an educational prototype. No insurer affiliation. It cannot approve a claim, select a plan for you or determine personal coverage.

## Start here on Windows
1. Extract the entire ZIP to a short writable path such as C:\Projects\PolicyGuide. Keep models, vectorstore, data and .streamlit beside app.py.
2. Install 64-bit Python 3.12 from https://www.python.org/downloads/ if needed. Include the Python launcher and add Python to PATH.
3. Double-click run.bat. It creates a local .venv and installs dependencies once. The first setup needs internet. Leave the terminal open. If the browser does not open, visit http://localhost:8501 or the local address printed by Streamlit. Stop with Ctrl+C.
4. Try a sample question. No key is required to search and compare excerpts. The local models and precomputed vectors are included.
5. For generated explanations, get a Gemini API key from https://aistudio.google.com/apikey and paste it into the sidebar. Check that Gemini explanations is enabled. Alternatively copy .env.example to .env beside app.py, set GEMINI_API_KEY and restart. Never commit or share your key.

## Other launch options
With Python 3.12 on Linux or macOS, run `sh run.sh` from this folder. The bundled quantized models were tested on x86-64 Linux CPUs. Windows and macOS were not tested. To run manually from an activated virtual environment:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

The app binds to loopback by default. Use it locally. A public multi-user deployment would require authentication, upload hardening, access controls, rate limits and a privacy review. No remote database is needed.

## A two-minute demo
- Choose Ask a policy, then Easy Health. Ask "What is the waiting period for pre-existing diseases?" Inspect the excerpt spanning PDF pages 24 and 25. Open the original to verify the clause.
- Choose Compare two, select my:Optima Secure and Optima Restore, then ask "How long is the free look period?" Check the independent source numbers in each column. The PDF pages of interest are 37 and 28 respectively.
- Turn on Show retrieval details for queries, scores, candidate counts and time. Scores are logits, not confidence percentages.
- Choose Search all and ask "What are the limits on cataract treatment?" Expand the passages under each matching title.

## Library and search in v2
1. Open Library. Select multiple trusted text PDFs, UTF-8 TXT or DOCX files together and click Index selected files. The limit is 15 MB per file. Convert legacy .doc files to DOCX and run OCR on scanned pages first. Each file gets its own result. Identical content is skipped even when renamed. Different versions can share a filename.
2. Review metadata for each upload. Local rules inspect labels and headings in the first four readable pages (up to 16,000 characters). They look for the insurer, title, UIN, version and document type. A version inferred from the UIN is marked. Missing details show as Unverified or use the filename for the title. Check against the original, correct mistakes and click Save details.
3. Saved uploads survive restarts. The local SQLite database is unencrypted at ~/.policyguide/library.sqlite3 (Windows %USERPROFILE%\.policyguide\library.sqlite3). Set POLICYGUIDE_HOME to a different folder before startup to change the location. Close the app before backing up the database. Delete saved document removes the local record and its index after confirmation. It does not erase external copies or backups.
4. Check Session only before indexing to avoid saving documents in SQLite. These uploads disappear when the session ends. Keep on this computer saves an individual temporary document. Chat history is session-only in both cases.
5. Search all runs retrieval separately for every bundled, saved and session document, then orders matches by best reranker score. Each result links source numbers to one document. Larger libraries take longer. Gemini receives at most 16 excerpts across policies, with one optional query expansion and one synthesis request. Additional matches remain visible locally. Findings citing different policies together or missing source IDs trigger a fallback to local evidence. Use Compare two for focused side-by-side review.

## Modes and limits
Local mode shows retrieved excerpts. Gemini mode adds standalone query rewriting and cited, structured findings with a status and missing details. Query expansion is optional. The default model is configured in config.py. If it is unavailable, enter a model ID supported by your Gemini account in the sidebar. With expansion on, a comparison can make four API requests. Gemini usage may incur charges. Failed requests show a warning and local evidence. Citations are checked for valid IDs, not for factual correctness. Verify wording, endorsements, policy schedule, dates and eligibility with the insurer. Missing evidence is not proof of exclusion.

In Gemini mode the question, recent history and selected passages go to Google. Do not use personal health details, IDs, financial records or confidential documents. Local mode uses no remote model API. Clear conversation resets chat. Changing policy selection or answer settings starts a fresh conversation. Use self-contained questions in local mode. Gemini can use the most recent three exchanges per policy to interpret follow-ups.

## Code map
- src/ingestion.py and src/chunking.py extract pages and split them into parents and searchable children. Per-page metadata includes insurer, policy name, UIN, filename and PDF page where applicable. Each selected document has its own FAISS and BM25 indexes. This enforces policy scope before either search runs.
- src/models.py runs the bundled quantized MiniLM models using ONNX Runtime. Normalized mean-pooled embeddings feed FAISS inner-product search.
- src/indexing.py reconstructs indexes from NumPy arrays and JSON with pickle disabled. No TechNova vectors or API keys are included. Bundled indexes are cached under vectorstore. src/library.py manages uploaded originals, metadata, split passages and embedding vectors in SQLite.
- src/retrieval.py combines keyword and vector rankings with RRF, restores parents and adds clause hints for PED, free look and cataract. Selected exact matches can include the next page when the clause crosses a boundary.
- src/reranking.py, src/refinement.py and src/rag_pipeline.py apply a cross-encoder, prefer relevant exact-clause matches and retain up to five excerpts within a character budget. Adjust MIN_RERANK_SCORE using your own validation data. A very high cutoff can hide good evidence.
- llm_client.py calls Gemini over REST. src/memory.py manages per-policy chat history. app.py provides the Streamlit UI.
- Thresholds and clause hints are heuristics. PDF tables or split clauses can be incomplete. The critical illness document is an endorsement, not a complete standalone policy.

## Testing and maintenance
Run these from the project root after activating the installed environment. On Windows you can replace python with .venv\Scripts\python.exe.

    python -m unittest discover -s tests -v
    python scripts/evaluate.py
    python scripts/build_index.py --force
    python scripts/check_gemini.py

Only the final command needs a real key in .env and makes a billable live request. It is optional. Automated Gemini tests use simulated responses. A live account was unavailable during packaging.

The included benchmark.json is a development smoke test on 10 manually selected policy/question pairs covering three question types. A hit means the specified PDF page appears among the first five passages. Some questions have additional valid pages. Dense retrieval hit 9/10, hybrid 10/10 and the final pipeline 10/10 in this run. The clause rules were tuned on these examples. Do not present this as held-out accuracy or answer quality. Add unseen questions and independent relevance labels before making performance claims.

To refresh a public policy, verify the edition and update the catalog metadata, URL, filename and SHA-256 digest before rebuilding. The original five PDFs are listed in data/catalog.json. Public assets are excluded from Git by default. If cloning a source-only copy, run python scripts/restore_assets.py before starting. It checks SHA-256 and stops if the upstream edition changed. See SOURCES.md before publishing.

## Troubleshooting
- Missing packages after moving a project? Recreate the virtual environment and run the launcher again. Windows DLL errors may require the Microsoft Visual C++ 2015–2022 Redistributable (x64).
- HTTP 400/403: check credentials and model access. 404: select an available model ID. 429: check your quota or try local mode.
- If the cached vectors are damaged, run python scripts/build_index.py --force. The app can also build missing public indexes on first use.
