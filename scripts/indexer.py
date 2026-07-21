# scripts/indexer.py
import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

# Allow running as `python scripts/indexer.py`: add the project root to sys.path
# so the `utils` package resolves regardless of the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logfire

from utils.config import INPUT_DIR
from utils.data_loader import download_and_extract_zip, load_and_parse_files
from utils.observability import setup_observability
from utils.vector_store import VectorStoreManager

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_indexing(input_directory: str, data_url: Optional[str] = None):
    """Run the full indexing process.

    The whole pipeline runs inside a Logfire span tree so each step (download,
    load, split, embed, save), its errors and its duration are traceable:
    index.run > index.load_documents > index.split > index.embed > index.save.
    """
    logging.info("--- Starting the indexing process ---")
    setup_observability()

    with logfire.span("index.run", input_dir=input_directory, from_url=bool(data_url)) as span:
        # --- Step 1: optional download and extraction ---
        if data_url:
            logging.info(f"Downloading data from URL: {data_url}")
            with logfire.span("index.download", url=data_url):
                success = download_and_extract_zip(data_url, input_directory)
            if not success:
                # Stop rather than risk indexing incomplete/stale data.
                logging.error("Download or extraction failed. Aborting.")
                span.set_attribute("error", "download_or_extraction_failed")
                return
        else:
            logging.info(f"No URL provided. Using local files in: {input_directory}")

        # --- Step 2: load and parse the source files ---
        logging.info(f"Loading and parsing files from: {input_directory}")
        documents = load_and_parse_files(input_directory)
        span.set_attribute("n_documents", len(documents))

        if not documents:
            logging.warning("No document was loaded or parsed. Check the input directory content.")
            logging.info("--- Indexing process finished (no document processed) ---")
            span.set_attribute("error", "no_document_loaded")
            return

        # --- Step 3: build/update the vector index ---
        logging.info("Initializing the vector store manager...")
        vector_store = VectorStoreManager()  # the constructor only loads an existing index

        logging.info("Building the FAISS index (this may take a while)...")
        # Splits, embeds, builds the index and persists it.
        vector_store.build_index(documents)

        n_chunks = vector_store.index.ntotal if vector_store.index else 0
        span.set_attribute("n_chunks_indexed", n_chunks)

        logging.info("--- Indexing process finished successfully ---")
        logging.info(f"Documents processed: {len(documents)}")
        if vector_store.index:
            logging.info(f"Chunks indexed: {n_chunks}")
        else:
            logging.warning("The final index could not be created or is empty.")
            span.set_attribute("error", "empty_index")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Indexing script for the RAG application")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=INPUT_DIR,
        help=f"Directory containing the source files (default: {INPUT_DIR})"
    )
    parser.add_argument(
        "--data-url",
        type=str,
        default=None,
        help="Optional URL to download and extract an inputs.zip archive"
    )
    args = parser.parse_args()

    run_indexing(input_directory=args.input_dir, data_url=args.data_url)
