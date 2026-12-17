"""Page-level smoke benchmark with manually identified target clauses."""

import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.indexing import load_policy
from src.rag_pipeline import ask_policy
from src.retrieval import retrieve


def run():
    docs = {}
    output = []
    for row in json.loads(Path("data/questions.json").read_text()):
        k = row["policy"]
        if k not in docs:
            docs[k] = load_policy(k)
        idx = docs[k]
        q = row["question"]
        dense, _ = retrieve(idx, [q], "dense")
        hybrid, _ = retrieve(idx, [q])
        results = ask_policy(idx, q)

        def pages(rows):
            return [d.metadata["page_number"] for d in rows[:5]]

        r = dict(
            **row,
            dense=pages(dense),
            hybrid=pages(hybrid),
            final=[d["page"] for d in results["refs"]],
        )
        print(k, row["page"], r["dense"], r["hybrid"], r["final"], flush=True)
        output.append(r)
    for mode in ["dense", "hybrid", "final"]:
        print(
            mode,
            "target page hits at 5",
            sum(r["page"] in r[mode] for r in output),
            "/",
            len(output),
        )
    Path("benchmark.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    run()
