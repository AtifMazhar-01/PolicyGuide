"""Page-aware local ingestion for policy-scoped search."""

import re
from io import BytesIO
from pathlib import Path
import docx2txt
from pypdf import PdfReader
from langchain_core.documents import Document


def load_pages(raw, meta):
    ext = Path(meta["filename"]).suffix.lower()
    if ext == ".pdf":
        pdf = PdfReader(BytesIO(raw))
        texts = [page.extract_text() or "" for page in pdf.pages]
    elif ext == ".txt":
        texts = [raw.decode("utf-8-sig")]
    elif ext == ".docx":
        texts = [docx2txt.process(BytesIO(raw))]
    else:
        raise ValueError("Only text PDFs, UTF-8 TXT and DOCX are supported.")
    docs = []
    for page, text in enumerate(texts, 1):
        if meta.get("insurer") == "HDFC ERGO":
            text = re.sub(
                r"(?s)^.{0,520}?HDFH[A-Z0-9]{10,20}\s*" + str(page) + r"\b", "", text
            )
        text = clean_text(text)
        if text:
            attrs = {**meta, "page_number": page if ext == ".pdf" else None}
            docs.append(Document(page_content=text, metadata=attrs))
    if not docs:
        raise ValueError("No readable text. Run OCR on scanned PDFs first.")
    return docs, len(texts)


def clean_text(text: str) -> str:
    """
    Remove the noise that PDF and DOCX extraction usually leaves behind.

    Raw extracted text is full of stray line breaks, repeated spaces and
    hyphenated words split across lines. Cleaning it first means the chunks we
    embed are closer to real sentences, which improves retrieval quality.

    Args:
        text: Raw text straight out of a document loader.

    Returns:
        The same text, tidied up.
    """
    if not text:
        return ""

    # Join words that a PDF split across two lines.
    # Example: "secu-\nrity" -> "security"
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

    # Collapse runs of spaces/tabs, but keep newlines: paragraph breaks are
    # the main signal our text splitter uses to cut text at sensible places.
    text = re.sub(r"[ \t]+", " ", text)

    # Three or more newlines become exactly two (one blank line).
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def guess_section(text: str) -> str:
    """
    Guess the section heading a piece of text belongs to.

    Policy documents are written as "Password Policy", "Refund Policy" and so
    on. Capturing that heading lets a citation say "Section: Password Policy",
    which is far more useful to a reader than a filename alone.

    Args:
        text: A chunk of document text.

    Returns:
        The heading we found, or an empty string if the text has no obvious
        heading. We deliberately keep this simple: a wrong guess only affects
        the citation label, never the answer itself.
    """
    for raw_line in text.split("\n")[:15]:
        line = raw_line.strip()

        # A heading is short, has a handful of words and does not end like a
        # sentence. "4. PASSWORD POLICY" passes; "We reset passwords." fails.
        if not (3 < len(line) <= 70) or line.endswith((".", ",", ";", ":")):
            continue
        if len(line.split()) > 8:
            continue

        # Does this line start like a numbered list item?
        # Examples: "1. Hello", "2) World", "10.3.4 item"
        # It matches: digits, optional ".digits" chunks, optional "." or ")" after the number,
        # then at least one space, then a real word.
        looks_numbered = re.match(r"^\d+(\.\d+)*[.)]?\s+\S", line) is not None
        if line.isupper() or line.istitle() or looks_numbered:
            # Strip a leading number so "4. Password Policy" becomes
            # "Password Policy".
            return re.sub(r"^\d+(\.\d+)*[.)]?\s+", "", line).strip()

    return ""
