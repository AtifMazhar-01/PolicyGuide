from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
PARENT_CHUNK_SIZE, PARENT_CHUNK_OVERLAP = 1300, 230
CHILD_CHUNK_SIZE, CHILD_CHUNK_OVERLAP = 410, 80
MEMORY_WINDOW = 3
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "-3.0"))
DOCS = ROOT / "data" / "documents"
MODELS = ROOT / "models"
CACHE = ROOT / "vectorstore"
