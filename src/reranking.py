"""Second stage. Score independent copies so sessions never share query scores."""

from src.models import predict


def rerank_documents(question, parents):
    if not parents:
        return []
    scores = predict([(question[:600], d.page_content) for d in parents], pair=True)
    ranked = []
    for doc, score in zip(parents, scores):
        copy = doc.model_copy(deep=True)
        copy.metadata["rerank_score"] = float(score)
        ranked.append(copy)
    return sorted(ranked, key=lambda d: d.metadata["rerank_score"], reverse=True)
