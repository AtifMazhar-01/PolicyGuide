# Sources and scope

Derived from the user's Advanced RAG Capstone Project Part 2. The session memory, parent/child chunking, RRF, and parent recovery use adapted course code. Policy selection, separate search indexes, local ONNX inference, clause windows, Gemini integration, structured findings, UI and tests are project changes. Credit the course and verify permission before publishing any starter code.

## Insurance documents
Public HDFC ERGO wording snapshots for local study, obtained from https://www.hdfcergo.com/download/policy-wordings/health . All rights in the PDFs remain with the original owners. Check permission before redistributing PDFs or derived caches. Always match the UIN to the individual schedule. PDF page numbers refer to physical file pages.

- my:Optima Secure (Policy wording, HDFHLIP26058V082526) — https://customer-portal-assets.hdfcergo.com/documents/PolicyWordings_myOptimaSecure-76673175551.pdf
- Optima Restore (Policy wording, HDFHLIP26055V102526) — https://customer-portal-assets.hdfcergo.com/documents/PolicyWordings_OptimaRestore-811520192624.pdf
- Easy Health (Policy wording, HDFHLIP26054V102526) — https://customer-portal-assets.hdfcergo.com/documents/PolicyWordings_EasyHealth-114935539788.pdf
- Arogya Sanjeevani (Retail policy wording, HDFHLIP20175V011920) — https://customer-portal-assets.hdfcergo.com/documents/arogya-sanjeevani-policy-retail-pw-570443039657.pdf
- my:health Critical Illness (Endorsement · read with base policy, HDFHLIA22141V032122) — https://customer-portal-assets.hdfcergo.com/documents/myhealth-critical-illness---pww(1)-697687100623.pdf

## Local models
Apache 2.0 license text is included in models/LICENSE.txt. The bundled tokenizer and quantized ONNX assets are unchanged. Exact URLs and checksums are in data/models.json.

- sentence-transformers/all-MiniLM-L6-v2 — https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- cross-encoder/ms-marco-MiniLM-L-6-v2 — https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2

## API
https://ai.google.dev/api/generate-content
