"""Optional: restore absent public assets using recorded upstream URLs and digests."""

import json, hashlib
from pathlib import Path
import requests

root = Path(__file__).resolve().parents[1]


def restore(path, entry):
    if path.exists():
        raw = path.read_bytes()
    else:
        response = requests.get(entry["url"], timeout=120)
        response.raise_for_status()
        raw = response.content
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(
            f"Unexpected content for {path.name}. Check the source version."
        )
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    print("Verified", path.name)


for path, entry in json.loads((root / "data/models.json").read_text()).items():
    restore(root / path, entry)
for entry in json.loads((root / "data/catalog.json").read_text()).values():
    restore(root / "data/documents" / entry["filename"], entry)
