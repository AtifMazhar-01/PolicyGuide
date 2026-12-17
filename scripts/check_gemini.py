"""Optional live integration test. One Gemini request, with public evidence only."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.indexing import load_policy
from llm_client import Gemini
from src.rag_pipeline import ask_policy

if not config.GEMINI_API_KEY:
    sys.exit("Set GEMINI_API_KEY in .env to run this optional check.")
result = ask_policy(
    load_policy("OptimaSecure"),
    "What is the free look period?",
    Gemini(config.GEMINI_API_KEY, config.GEMINI_MODEL),
    expand=False,
)
if not result["answer"]:
    sys.exit(" ".join(result["warnings"]) or "No evidence found")
print(result["answer"])
print("Source pages:", [e["page"] for e in result["refs"]])
