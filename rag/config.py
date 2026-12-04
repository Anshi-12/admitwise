"""Central settings for the AdmitWise RAG pipeline.

Values come from environment variables (or rag/.env). Model names are
configurable because Gemini model IDs change over time.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

RAG_DIR = Path(__file__).resolve().parent
REPO_ROOT = RAG_DIR.parent

load_dotenv(RAG_DIR / ".env")

# --- API / models -----------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))

# Free-tier friendly pacing: max LLM calls per minute (0 = no limit).
LLM_RPM = int(os.getenv("LLM_RPM", "8"))
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "50"))

# --- Retrieval --------------------------------------------------------------
CANDIDATES = int(os.getenv("RAG_CANDIDATES", "20"))  # fused list sent to reranker
TOP_K = int(os.getenv("RAG_TOP_K", "6"))  # chunks given to the LLM
RRF_K = int(os.getenv("RAG_RRF_K", "60"))
RERANKER = os.getenv("RAG_RERANKER", "llm")  # llm | cross-encoder | none
CROSS_ENCODER_MODEL = os.getenv(
    "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# --- Chunking ---------------------------------------------------------------
CHUNK_CHARS = int(os.getenv("RAG_CHUNK_CHARS", "1000"))
CHUNK_MIN_CHARS = int(os.getenv("RAG_CHUNK_MIN_CHARS", "200"))

# --- Paths ------------------------------------------------------------------
SOURCES_FILE = RAG_DIR / "sources.yaml"
STORE_DIR = Path(os.getenv("RAG_STORE_DIR", str(RAG_DIR / "store")))
DOCS_FILE = STORE_DIR / "docs.jsonl"
CHUNKS_FILE = STORE_DIR / "chunks.jsonl"
INDEX_DIR = STORE_DIR / "index"
EMBED_CACHE_FILE = STORE_DIR / "embed_cache.npz"
ANSWER_CACHE_FILE = STORE_DIR / "answer_cache.json"
EVAL_DIR = RAG_DIR / "eval"

# Teammates' outputs (read-only for Person 3)
PROGRAMS_CSV = Path(os.getenv("PROGRAMS_CSV", str(REPO_ROOT / "data" / "programs.csv")))

ABSTAIN_TOKEN = "ABSTAIN"
ABSTAIN_MESSAGE = (
    "I couldn't find this in the official sources I have indexed, so I won't guess. "
    "Please check the official government or university page directly."
)


def require_key() -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy rag/.env.example to rag/.env and add your key."
        )
    return GEMINI_API_KEY
