# utils/vector_store.py
import os
import pickle
import time
import faiss
import logfire
import numpy as np
import logging
from typing import Dict, List, Optional

from mistralai.client import Mistral, errors
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document  # expected input format of the splitter
from pydantic import ValidationError

from .models import Chunk, SearchResult

from .config import (
    MISTRAL_API_KEY, EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE,
    FAISS_INDEX_FILE, DOCUMENT_CHUNKS_FILE, CHUNK_SIZE, CHUNK_OVERLAP
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Free "Experiment" tier allows ~1 request/second: pause between API calls.
API_CALL_INTERVAL_S = 1.1
MAX_RETRIES = 3


class VectorStoreManager:
    """Creates, loads and searches a FAISS index of document chunks."""

    def __init__(self):
        self.index: Optional[faiss.Index] = None
        self.document_chunks: List[Dict[str, any]] = []
        self.mistral_client = Mistral(api_key=MISTRAL_API_KEY)
        self._load_index_and_chunks()

    def _load_index_and_chunks(self):
        """Load the FAISS index and the chunk list if the files exist."""
        if os.path.exists(FAISS_INDEX_FILE) and os.path.exists(DOCUMENT_CHUNKS_FILE):
            try:
                logging.info(f"Loading FAISS index from {FAISS_INDEX_FILE}...")
                self.index = faiss.read_index(FAISS_INDEX_FILE)
                logging.info(f"Loading chunks from {DOCUMENT_CHUNKS_FILE}...")
                with open(DOCUMENT_CHUNKS_FILE, 'rb') as f:
                    self.document_chunks = pickle.load(f)
                logging.info(f"Loaded index ({self.index.ntotal} vectors) and {len(self.document_chunks)} chunks.")
            except Exception as e:
                logging.error(f"Failed to load index/chunks: {e}")
                self.index = None
                self.document_chunks = []
        else:
            logging.warning("FAISS index or chunk files not found. The index is empty.")

    @logfire.instrument("index.split")
    def _split_documents_to_chunks(self, documents: List[Dict[str, any]]) -> List[Dict[str, any]]:
        """Split documents into chunks, keeping per-chunk metadata.

        Traced as the `index.split` span (chunk count and average size).
        """
        logging.info(f"Splitting {len(documents)} documents into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,  # measured in characters
            add_start_index=True,
        )

        all_chunks = []
        for doc_counter, doc in enumerate(documents):
            langchain_doc = Document(page_content=doc["page_content"], metadata=doc["metadata"])
            chunks = text_splitter.split_documents([langchain_doc])
            logging.info(f"  Document '{doc['metadata'].get('filename', 'N/A')}' split into {len(chunks)} chunks.")

            for i, chunk in enumerate(chunks):
                candidate = {
                    "id": f"{doc_counter}_{i}",
                    "text": chunk.page_content,
                    "metadata": {
                        **chunk.metadata,  # inherited from the document (source, category, ...)
                        "chunk_id_in_doc": i,
                        "start_index": chunk.metadata.get("start_index", -1)
                    }
                }
                # Pydantic gate: reject empty/malformed chunks before embedding
                try:
                    all_chunks.append(Chunk.model_validate(candidate).model_dump())
                except ValidationError as e:
                    logging.warning(f"Chunk {candidate['id']} rejected by validation: {e.errors()[0]['msg']}")

        avg_size = round(sum(len(c["text"]) for c in all_chunks) / len(all_chunks)) if all_chunks else 0
        logfire.info("Documents split into chunks", n_documents=len(documents),
                     n_chunks=len(all_chunks), avg_chunk_chars=avg_size,
                     chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        logging.info(f"Created {len(all_chunks)} validated chunks in total.")
        return all_chunks

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Call the Mistral embeddings API for one batch, with retry/backoff.

        Raises RuntimeError after MAX_RETRIES failures: indexing zero vectors
        silently would bias every later similarity search.
        """
        last_error: Optional[Exception] = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.mistral_client.embeddings.create(
                    model=EMBEDDING_MODEL,
                    inputs=texts,
                )
                return [item.embedding for item in response.data]
            except errors.SDKError as e:
                last_error = e
                status = getattr(e, "status_code", None)
                wait = attempt * 2 if status == 429 else attempt  # longer backoff when rate-limited
                logging.warning(f"Mistral API error (status={status}), attempt {attempt}/{MAX_RETRIES}. Retrying in {wait}s...")
                logfire.warn("Embedding API error, retrying", status_code=status,
                             attempt=attempt, max_retries=MAX_RETRIES, wait_s=wait)
                time.sleep(wait)
            except Exception as e:
                last_error = e
                logging.warning(f"Unexpected embedding error, attempt {attempt}/{MAX_RETRIES}: {e}")
                logfire.warn("Unexpected embedding error, retrying",
                             attempt=attempt, max_retries=MAX_RETRIES, error=str(e))
                time.sleep(attempt)
        logfire.error("Embedding generation failed", attempts=MAX_RETRIES, error=str(last_error))
        raise RuntimeError(f"Embedding generation failed after {MAX_RETRIES} attempts: {last_error}")

    def _generate_embeddings(self, chunks: List[Dict[str, any]]) -> Optional[np.ndarray]:
        """Generate embeddings for all chunks through the Mistral API."""
        if not MISTRAL_API_KEY:
            logging.error("Cannot generate embeddings: MISTRAL_API_KEY is missing.")
            return None
        if not chunks:
            logging.warning("No chunks provided for embedding generation.")
            return None

        logging.info(f"Generating embeddings for {len(chunks)} chunks (model: {EMBEDDING_MODEL})...")
        all_embeddings: List[List[float]] = []
        total_batches = (len(chunks) + EMBEDDING_BATCH_SIZE - 1) // EMBEDDING_BATCH_SIZE

        # `index.embed` reports the observed performance of the slowest, most
        # rate-limited step: duration per batch and overall throughput.
        with logfire.span("index.embed", n_chunks=len(chunks), model=EMBEDDING_MODEL,
                          n_batches=total_batches) as span:
            started = time.monotonic()
            for i in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
                batch_num = (i // EMBEDDING_BATCH_SIZE) + 1
                batch_texts = [chunk["text"] for chunk in chunks[i:i + EMBEDDING_BATCH_SIZE]]
                logging.info(f"  Processing batch {batch_num}/{total_batches} ({len(batch_texts)} chunks)")
                batch_started = time.monotonic()
                all_embeddings.extend(self._embed_texts(batch_texts))
                logfire.debug("Embedding batch done", batch=batch_num, total_batches=total_batches,
                              n_texts=len(batch_texts),
                              duration_s=round(time.monotonic() - batch_started, 2))
                time.sleep(API_CALL_INTERVAL_S)  # respect the free-tier rate limit

            elapsed = time.monotonic() - started
            span.set_attribute("duration_s", round(elapsed, 1))
            span.set_attribute("chunks_per_s", round(len(chunks) / elapsed, 2) if elapsed else None)

        embeddings_array = np.array(all_embeddings).astype('float32')
        logging.info(f"Embeddings generated. Shape: {embeddings_array.shape}")
        return embeddings_array

    def build_index(self, documents: List[Dict[str, any]]):
        """Build the FAISS index from raw documents."""
        if not documents:
            logging.warning("No documents provided to build the index.")
            return

        # 1. Split into chunks
        self.document_chunks = self._split_documents_to_chunks(documents)
        if not self.document_chunks:
            logging.error("Splitting produced no chunks. Cannot build the index.")
            return

        # 2. Generate embeddings
        try:
            embeddings = self._generate_embeddings(self.document_chunks)
        except RuntimeError as e:
            logging.error(str(e))
            embeddings = None
        if embeddings is None or embeddings.shape[0] != len(self.document_chunks):
            logging.error("Embedding generation failed or count mismatch. Aborting index build.")
            # Clean up to avoid an inconsistent on-disk state
            self.document_chunks = []
            self.index = None
            if os.path.exists(FAISS_INDEX_FILE):
                os.remove(FAISS_INDEX_FILE)
            if os.path.exists(DOCUMENT_CHUNKS_FILE):
                os.remove(DOCUMENT_CHUNKS_FILE)
            return

        # 3. Build a cosine-similarity index: normalize + inner product
        dimension = embeddings.shape[1]
        logging.info(f"Creating FAISS index (cosine similarity, dimension {dimension})...")
        with logfire.span("index.build_faiss", dimension=dimension, n_vectors=len(embeddings)):
            faiss.normalize_L2(embeddings)
            self.index = faiss.IndexFlatIP(dimension)
            self.index.add(embeddings)
        logging.info(f"FAISS index created with {self.index.ntotal} vectors.")

        # 4. Persist index and chunks
        self._save_index_and_chunks()

    @logfire.instrument("index.save")
    def _save_index_and_chunks(self):
        """Persist the FAISS index and the chunk list to disk."""
        if self.index is None or not self.document_chunks:
            logging.warning("Attempted to save an empty index or chunk list.")
            logfire.warn("Attempted to save an empty index or chunk list")
            return

        os.makedirs(os.path.dirname(FAISS_INDEX_FILE), exist_ok=True)
        os.makedirs(os.path.dirname(DOCUMENT_CHUNKS_FILE), exist_ok=True)

        try:
            logging.info(f"Saving FAISS index to {FAISS_INDEX_FILE}...")
            faiss.write_index(self.index, FAISS_INDEX_FILE)
            logging.info(f"Saving chunks to {DOCUMENT_CHUNKS_FILE}...")
            with open(DOCUMENT_CHUNKS_FILE, 'wb') as f:
                pickle.dump(self.document_chunks, f)
            logging.info("Index and chunks saved.")
            logfire.info("Index and chunks saved", n_vectors=self.index.ntotal,
                         n_chunks=len(self.document_chunks), index_file=FAISS_INDEX_FILE)
        except Exception as e:
            logging.error(f"Failed to save index/chunks: {e}")
            logfire.error("Failed to save index/chunks", error=str(e))

    def search(self, query_text: str, k: int = 5, min_score: float = None) -> List[Dict[str, any]]:
        """
        Return the k most relevant chunks for a query.

        Args:
            query_text: the user query
            k: number of results to return
            min_score: minimum similarity (0-1) required to keep a result

        Returns:
            List of chunk dicts with their similarity scores.
        """
        if self.index is None or not self.document_chunks:
            logging.warning("Search impossible: the FAISS index is not loaded or empty.")
            return []
        if not MISTRAL_API_KEY:
            logging.error("Search impossible: MISTRAL_API_KEY is required to embed the query.")
            return []

        logging.info(f"Searching the {k} most relevant chunks for: '{query_text}'")
        try:
            # 1. Embed the query (input must be a list) and normalize for cosine similarity
            query_embedding = np.array([self._embed_texts([query_text])[0]]).astype('float32')
            faiss.normalize_L2(query_embedding)

            # 2. Query the FAISS index. With IndexFlatIP the score is the inner
            #    product, i.e. cosine similarity on normalized vectors. Fetch
            #    extra results when a minimum score will filter some out.
            search_k = k * 3 if min_score is not None else k
            scores, indices = self.index.search(query_embedding, search_k)

            # 3. Format the results
            results = []
            if indices.size > 0:
                for i, idx in enumerate(indices[0]):
                    if not (0 <= idx < len(self.document_chunks)):
                        logging.warning(f"FAISS index {idx} out of bounds (chunks: {len(self.document_chunks)}).")
                        continue
                    chunk = self.document_chunks[idx]
                    raw_score = float(scores[0][i])
                    similarity = raw_score * 100  # report as a percentage

                    min_score_percent = min_score * 100 if min_score is not None else 0
                    if min_score is not None and similarity < min_score_percent:
                        logging.debug(f"Chunk filtered out (score {similarity:.2f}% < min {min_score_percent:.2f}%)")
                        continue

                    # Pydantic gate: guarantee the shape of what leaves retrieval
                    try:
                        result = SearchResult(
                            score=similarity,
                            raw_score=raw_score,
                            text=chunk["text"],
                            metadata=chunk["metadata"],  # source, category, chunk_id_in_doc...
                        )
                        results.append(result.model_dump())
                    except ValidationError as e:
                        logging.warning(f"Search result for chunk {chunk.get('id')} rejected: {e.errors()[0]['msg']}")

            # Highest similarity first, capped at k results
            results.sort(key=lambda x: x["score"], reverse=True)
            results = results[:k]

            logging.info(f"{len(results)} relevant chunks found.")
            return results

        except RuntimeError as e:
            logging.error(f"Query embedding failed: {e}")
            return []
        except Exception as e:
            logging.error(f"Unexpected error during search: {e}")
            return []
