# utils/config.py
import os
from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

# --- API key ---
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
if not MISTRAL_API_KEY:
    print("⚠️ Attention: La clé API Mistral (MISTRAL_API_KEY) n'est pas définie dans le fichier .env")

# --- Mistral models ---
EMBEDDING_MODEL = "mistral-embed"
MODEL_NAME = "mistral-small-latest"  # or e.g. mistral-large-latest

# --- Indexing configuration ---
INPUT_DIR = "inputs"                # source documents directory
VECTOR_DB_DIR = "vector_db"         # FAISS index + chunks storage
FAISS_INDEX_FILE = os.path.join(VECTOR_DB_DIR, "faiss_index.idx")
DOCUMENT_CHUNKS_FILE = os.path.join(VECTOR_DB_DIR, "document_chunks.pkl")

CHUNK_SIZE = 1500                   # chunk size in *characters* (~512 tokens)
CHUNK_OVERLAP = 150                 # overlap in *characters*
EMBEDDING_BATCH_SIZE = 32           # batch size for the embeddings API

# --- Search configuration ---
SEARCH_K = 5                        # default number of chunks to retrieve

# --- Database configuration ---
DATABASE_DIR = "database"
DATABASE_FILE = os.path.join(DATABASE_DIR, "interactions.db")
DATABASE_URL = f"sqlite:///{DATABASE_FILE}"  # SQLAlchemy URL

# --- Application configuration ---
APP_TITLE = "NBA Analyst AI"
NAME = "NBA"  # organization name shown in the UI
