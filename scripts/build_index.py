import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.indexing import catalog, load_policy

if __name__ == "__main__":
    for key in catalog():
        index = load_policy(key, force="--force" in sys.argv)
        print(
            key,
            index.pages,
            "pages",
            len(index.parents),
            "parents",
            len(index.children),
            "children",
            flush=True,
        )
