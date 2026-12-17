import config


def refine_context(ranked, limit=5, budget=6800):
    selected = []
    for doc in ranked:
        if doc.metadata["rerank_score"] < config.MIN_RERANK_SCORE:
            break
        if len(doc.page_content) <= budget:
            selected.append(doc)
            budget -= len(doc.page_content)
        if len(selected) == limit:
            break
    return selected
