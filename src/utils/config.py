"""
Central config for PaperCrew. Import constants from here rather than
hardcoding paths/model names in individual modules.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

CORPUS_JSON_PATH = RAW_DATA_DIR / "corpus.json"
EMBEDDINGS_PATH = PROCESSED_DATA_DIR / "embeddings.npy"
FAISS_INDEX_PATH = PROCESSED_DATA_DIR / "faiss.index"

# --- Corpus / niche selection ---
# Keep this narrow -- see roadmap notes on why the corpus is deliberately
# small and curated rather than "search all of arXiv".
CORPUS_NAME = os.getenv("PAPERCREW_CORPUS_NAME", "retrieval augmented generation")
ARXIV_MAX_RESULTS = int(os.getenv("PAPERCREW_MAX_RESULTS", 250))

# --- Embedding / retrieval ---
EMBEDDING_MODEL_NAME = os.getenv("PAPERCREW_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
DEFAULT_TOP_K = int(os.getenv("PAPERCREW_TOP_K", 8))

# --- Clustering / gap finding ---
GAP_FINDER_N_CLUSTERS = int(os.getenv("PAPERCREW_GAP_CLUSTERS", 4))

# --- LLM provider ---
# Hugging Face free Inference API only -- open-source model, hosted,
# works locally and once deployed with no local model server and no
# paid key. Free account + token: https://huggingface.co/settings/tokens
HF_MODEL_NAME = os.getenv("PAPERCREW_HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")

# Ensure data dirs exist so ingestion/embedding scripts don't fail on a
# fresh clone.
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)