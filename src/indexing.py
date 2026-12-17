"""Content-addressed per-policy stores. Only public catalog files are cached on disk."""

import hashlib, json, tempfile, os
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
import config
from src.ingestion import load_pages
from src.chunking import split_documents, build_parent_lookup
from src.models import predict
import re


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class PolicyIndex:
    def __init__(self, meta, parents, children, vectors, pages):
        self.meta, self.pages = meta, pages
        self.parents = build_parent_lookup(parents)
        self.children = children
        self.bm25 = BM25Okapi([tokens(d.page_content) for d in children])
        self.store = faiss.IndexFlatIP(vectors.shape[1])
        self.store.add(vectors)


def catalog():
    return json.loads((config.ROOT / "data/catalog.json").read_text(encoding="utf8"))


def build(raw, meta, cache=False, force=False):
    digest = hashlib.sha256(raw).hexdigest()
    if meta.get("sha256", digest) != digest:
        raise ValueError(
            "Policy PDF differs from the catalog. Check its version and source."
        )
    signature = (
        digest,
        meta,
        "minilm-v1",
        config.PARENT_CHUNK_SIZE,
        config.PARENT_CHUNK_OVERLAP,
        config.CHILD_CHUNK_SIZE,
        config.CHILD_CHUNK_OVERLAP,
    )
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    dest = config.CACHE / (key + ".npz")
    if cache and not force and dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            parents, children, pages = json.loads(f["data"].item())
            return PolicyIndex(
                meta,
                [Document(**d) for d in parents],
                [Document(**d) for d in children],
                f["vectors"],
                pages,
            )
    docs, pages = load_pages(raw, meta)
    parents, children = split_documents(docs)
    vectors = predict([d.page_content for d in children])
    if cache:
        config.CACHE.mkdir(exist_ok=True)

        def convert(rows):
            return [
                dict(page_content=d.page_content, metadata=d.metadata) for d in rows
            ]

        data = json.dumps([convert(parents), convert(children), pages])
        with tempfile.NamedTemporaryFile(dir=config.CACHE, delete=False) as tmp:
            np.savez_compressed(tmp, data=data, vectors=vectors)
        os.replace(tmp.name, dest)
    return PolicyIndex(meta, parents, children, vectors, pages)


def load_policy(key, force=False):
    meta = catalog()[key]
    return build((config.DOCS / meta["filename"]).read_bytes(), meta, True, force)
