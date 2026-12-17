"""Policy-scoped hybrid search. RRF and parent lookup adapted from Part 2."""

from typing import Dict, List
from langchain_core.documents import Document
import numpy as np
from src.indexing import tokens
from src.models import predict


def retrieve(index, queries, mode="hybrid"):
    rankings = []
    for q in queries:
        if mode != "keyword":
            _, ids = index.store.search(predict([q]), min(12, len(index.children)))
            rankings.append([index.children[i] for i in ids[0] if i >= 0])
        if mode != "dense":
            scores = index.bm25.get_scores(tokens(q))
            rankings.append(
                [index.children[i] for i in np.argsort(-scores)[:12] if scores[i] > 0]
            )
    children = fuse_results(rankings, 20)
    return recover_parents(children, index.parents), children


def fuse_results(ranked_lists: List[List[Document]], top_k: int) -> List[Document]:
    """
    Merge several result lists into one, using Reciprocal Rank Fusion (RRF).

    We now have many result lists (one per query, per search method) and need
    a single ranking. RRF is the simple, standard way to do this: a document
    scores 1 / (60 + its position) in every list it appears in, and the scores
    are added up. A chunk that several searches agree on rises to the top.

    Args:
        ranked_lists: Each inner list is one search result, best match first.
        top_k: How many documents to keep.

    Returns:
        A single de-duplicated list of documents, best first.

    Example:
        Chunk A is 1st in one list and 3rd in another:
            1/(60+0) + 1/(60+2) = 0.0328
        Chunk B is 1st in one list only:
            1/(60+0) = 0.0167
        So chunk A wins.
    """
    # The constant 60 comes from the original RRF paper. It stops the very
    # first result from completely dominating everything below it.
    rrf_constant = 60

    scores: Dict[str, float] = {}
    documents: Dict[str, Document] = {}

    for ranked_list in ranked_lists:
        for position, document in enumerate(ranked_list):
            chunk_id = document.metadata.get("chunk_id", document.page_content[:80])
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (
                rrf_constant + position
            )
            documents[chunk_id] = document

    best_ids = sorted(scores, key=lambda key: scores[key], reverse=True)[:top_k]
    return [documents[chunk_id] for chunk_id in best_ids]


def recover_parents(
    children: List[Document],
    parent_lookup: Dict[str, Document],
) -> List[Document]:
    """
    Replace each retrieved child chunk with the larger parent chunk it came from.

    The small child chunk was perfect for *finding* the right place in the
    document, but it is often too short to *answer* from. Its parent holds the
    surrounding sentences the LLM needs, so we hand the parent over instead.

    Args:
        children: Child chunks returned by hybrid retrieval, best first.
        parent_lookup: Mapping of parent_id to parent Document.

    Returns:
        Parent documents in the same order, with duplicates removed. Two
        children from the same parent collapse into a single parent, which
        also stops us from sending the same text to the LLM twice.
    """
    parents: List[Document] = []
    seen_parent_ids = set()

    for child in children:
        parent_id = child.metadata.get("parent_id")
        parent = parent_lookup.get(parent_id)

        if parent is None:
            # No parent found (for example an index built by an older
            # version), so we keep the child rather than losing the result.
            parents.append(child)
            continue

        if parent_id not in seen_parent_ids:
            seen_parent_ids.add(parent_id)
            parents.append(parent)

    return parents


def clause_hint(question):
    """Expand common policy terms with IRDAI-style codes used in these wordings."""
    import re

    q = question.lower()
    if re.search(r"\bped\b|pre[- ]?existing", q):
        return (
            "excl01",
            "Pre-existing diseases PED waiting period Excl01 continuous coverage",
        )
    if "free look" in q or "free-look" in q:
        return (
            "free look period",
            "Free look period cancellation refund on receipt of policy",
        )
    if "cataract" in q:
        return "cataract", "Cataract treatment surgery limit per eye sum insured"
    return "", ""


def clause_window(index, passage, anchor):
    """Give a clause near a page break its continuation and both page numbers."""
    pos = passage.page_content.lower().find(anchor)
    if pos < 0 or len(passage.page_content) - pos > 460:
        return passage
    ordered = list(index.parents)
    n = ordered.index(passage.metadata["parent_id"])
    if n + 1 >= len(ordered):
        return passage
    following = index.parents[ordered[n + 1]]
    page = passage.metadata["page_number"]
    nxt = following.metadata["page_number"]
    if page and nxt != page and nxt != page + 1:
        return passage
    text = passage.page_content[max(0, pos - 120) :]
    if page == nxt:
        # Remove overlap between consecutive chunks from the same page.
        if anchor in following.page_content.lower():
            return following
        overlap = next(
            (
                i
                for i in range(min(230, len(text)), 0, -1)
                if text[-i:] == following.page_content[:i]
            ),
            0,
        )
        suffix = following.page_content[overlap:]
    else:
        suffix = f"\n[PDF page {nxt}]\n" + following.page_content
    return Document(
        page_content=(text + " " + suffix)[:1450],
        metadata={**passage.metadata, "end_page": nxt},
    )
