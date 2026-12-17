"""Single-user document library. A row contains an original and its full local index."""

from contextlib import contextmanager
from pathlib import Path
from io import BytesIO
import hashlib
import json
import os
import re
import sqlite3

import numpy as np
from langchain_core.documents import Document
import config
from src.indexing import PolicyIndex, catalog
from src.chunking import split_documents
from src.models import predict
from src.ingestion import load_pages

UNKNOWN = "Unverified"
FIELDS = ("name", "insurer", "uin", "version", "kind")
SCHEMA = (
    f"minilm-v1:{config.PARENT_CHUNK_SIZE}:{config.PARENT_CHUNK_OVERLAP}:"
    f"{config.CHILD_CHUNK_SIZE}:{config.CHILD_CHUNK_OVERLAP}"
)


def extract_metadata(text, filename):
    """Look for explicit labels first. Recognize Indian product IDs and common headings."""
    text = text[:16000]
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    def field(labels):
        match = re.search(
            r"(?im)^[ \t]*(?:"
            + labels
            + r")[ \t]*(?:[:=|–-][ \t]*|\n[ \t]*)([^\r\n|]{1,150})",
            text,
        )
        return match[1].strip() if match else ""

    uin = field(r"uin|unique identification (?:number|no\.?)|product uin")
    code = re.search(r"\b[A-Z]{3,8}\d{4,6}V\d{2,3}\d{4}\b", text, re.I)
    if code:
        uin = code[0].upper()
    if not re.fullmatch(r"[A-Za-z0-9./_-]{3,80}", uin):
        uin = UNKNOWN
    version = field(r"(?:policy |document )?version(?: no\.?)?|revision|edition")
    marker = re.search(r"V(\d{2,3})\d{4}$", uin, re.I)
    if not version and marker:
        version = "V" + marker[1] + " (from UIN)"
    insurer = field(r"insurer(?: name)?|insurance company(?: name)?|company name")
    name = field(
        r"(?:insurance )?(?:policy|product|plan)(?: name| title)?|name of (?:the )?(?:policy|product|plan)"
    )
    if not insurer:
        insurer = next(
            (
                s
                for s in lines[:10]
                if len(s) < 115
                and re.search(
                    r"\binsurance(?: company| co\.?)? (?:limited|ltd\.?)$", s, re.I
                )
            ),
            UNKNOWN,
        )
    if not name:
        for i, line in enumerate(lines[:10]):
            if re.fullmatch(
                r"policy wordings?|endorsement document|policy document", line, re.I
            ) and i + 1 < len(lines):
                title = lines[i + 1]
                if len(title) < 100 and not re.match(
                    r"(?i)^(?:uin|version|table of contents|section|insurer)\b", title
                ):
                    name = title
                    break
    heading = " ".join(lines[:5]).lower()
    kind = (
        "Endorsement"
        if "endorsement document" in heading
        else ("Policy wording" if "policy wording" in heading else "Uploaded document")
    )
    return dict(
        filename=filename,
        name=name or Path(filename).stem,
        insurer=insurer,
        uin=uin,
        version=version or UNKNOWN,
        kind=kind,
        extracted_name=bool(name),
    )


def prepare(filename, raw):
    filename = Path(filename.replace(chr(92), "/")).name
    if not raw or len(raw) > 15 * 1024 * 1024:
        raise ValueError("Choose a nonempty file up to 15 MB.")
    if Path(filename).suffix.lower() not in {".docx", ".txt", ".pdf"}:
        raise ValueError("Expected a PDF, DOCX or UTF-8 TXT file.")
    docs, pages = load_pages(raw, dict(filename=filename))
    meta = extract_metadata("\n".join(d.page_content for d in docs[:4]), filename)
    meta.update(sha256=hashlib.sha256(raw).hexdigest(), pages=pages)
    for doc in docs:
        doc.metadata.update(meta)
    parents, children = split_documents(docs)
    if not children:
        raise ValueError("No readable passages.")
    vectors = predict([c.page_content for c in children])
    return PolicyIndex(meta, parents, children, vectors, pages)


def pack(idx):
    def rows(docs):
        return [(d.page_content, d.metadata) for d in docs]

    out = BytesIO()
    np.savez_compressed(
        out,
        data=json.dumps([rows(idx.parents.values()), rows(idx.children)]),
        vectors=idx.store.reconstruct_n(0, idx.store.ntotal),
    )
    return out.getvalue()


def unpack(meta, raw):
    def restore(rows):
        return [
            Document(page_content=text, metadata={**attrs, **meta})
            for text, attrs in rows
        ]

    with np.load(BytesIO(raw), allow_pickle=False) as data:
        parents, children = json.loads(data["data"].item())
        return PolicyIndex(
            meta, restore(parents), restore(children), data["vectors"], meta["pages"]
        )


class Library:
    def __init__(self, folder=None):
        self.folder = Path(
            folder or os.getenv("POLICYGUIDE_HOME") or Path.home() / ".policyguide"
        )
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.db = self.folder / "library.sqlite3"
        with self.connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS files (
             id TEXT PRIMARY KEY, metadata TEXT NOT NULL, original BLOB NOT NULL,
             signature TEXT NOT NULL, packed BLOB NOT NULL)""")
        self.db.chmod(0o600)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db, timeout=20)
        try:
            with db:
                yield db
        finally:
            db.close()

    def entries(self):
        with self.connect() as db:
            return {
                k: json.loads(meta)
                for k, meta in db.execute(
                    "SELECT id,metadata FROM files ORDER BY rowid DESC"
                )
            }

    def save(self, idx, raw):
        key = hashlib.sha256(raw).hexdigest()
        if key != idx.meta["sha256"]:
            raise ValueError("Document hash mismatch.")
        with self.connect() as db:
            return (
                db.execute(
                    "INSERT OR IGNORE INTO files VALUES(?,?,?,?,?)",
                    (key, json.dumps(idx.meta), raw, SCHEMA, pack(idx)),
                ).rowcount
                == 1
            )

    def update(self, key, values):
        with self.connect() as db:
            meta = json.loads(
                db.execute("SELECT metadata FROM files WHERE id=?", (key,)).fetchone()[
                    0
                ]
            )
            for f in FIELDS:
                if f in values:
                    meta[f] = values[f].strip() or UNKNOWN
            if meta["name"] == UNKNOWN:
                raise ValueError("Enter a policy name.")
            meta["reviewed"] = True
            db.execute(
                "UPDATE files SET metadata=? WHERE id=?", (json.dumps(meta), key)
            )

    def delete(self, key):
        with self.connect() as db:
            db.execute("DELETE FROM files WHERE id=?", (key,))

    def original(self, key):
        with self.connect() as db:
            row = db.execute("SELECT original FROM files WHERE id=?", (key,)).fetchone()
        if row is None:
            raise FileNotFoundError("Document removed. Refresh the library.")
        return row[0]

    def load(self, key):
        with self.connect() as db:
            row = db.execute(
                "SELECT metadata,signature,packed FROM files WHERE id=?", (key,)
            ).fetchone()
        if row is None:
            raise FileNotFoundError("Document removed. Refresh the library.")
        meta = json.loads(row[0])
        if row[1] == SCHEMA:
            return unpack(meta, row[2])
        idx = prepare(meta["filename"], self.original(key))
        data = pack(idx)
        with self.connect() as db:
            db.execute(
                "UPDATE files SET packed=?,signature=? WHERE id=?", (data, SCHEMA, key)
            )
        return unpack(meta, data)


def import_batch(files, lib, temporary, session_only=False):
    """Each file succeeds independently. Same bytes under a new name are a duplicate."""
    # Session uploads must never read or write the shared SQLite library.
    session_only = session_only or not callable(getattr(lib, "save", None))
    known = {m["sha256"] for m in catalog().values()}
    if not session_only:
        known.update(lib.entries())
    results = []
    for name, raw in files:
        key = hashlib.sha256(raw).hexdigest()
        try:
            if key in known or (session_only and key in temporary):
                status = "Duplicate skipped"
            else:
                idx = temporary[key][0] if key in temporary else prepare(name, raw)
                if session_only:
                    temporary[key] = (idx, raw)
                    status = "Session only"
                else:
                    status = (
                        "Saved locally" if lib.save(idx, raw) else "Duplicate skipped"
                    )
                    known.add(key)
                    temporary.pop(key, None)
        except Exception as exc:
            status = f"Skipped ({type(exc).__name__}). Check format, size, password and text layer."
        results.append({"File": name, "Result": status})
    return results
