import os
import pickle
from typing import List, Optional

import faiss
import numpy as np

from src.embedding import EmbeddingPipeline


class FaissVectorStore:

    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        self.faiss_path = os.path.join(
            self.persist_dir, "faiss.index"
        )
        self.meta_path = os.path.join(
            self.persist_dir, "metadata.pkl"
        )

        self.embedding_pipeline = EmbeddingPipeline(
            model_name=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # Reuse the same model for document and query embeddings.
        self.model = self.embedding_pipeline.model

        self.index = None
        self.metadata = []

    def build_from_documents(self, documents: List):
        if not documents:
            raise ValueError("No documents were provided to build the index.")

        print(
            f"[INFO] Building vector store from "
            f"{len(documents)} documents..."
        )

        chunks = self.embedding_pipeline.chunk_documents(documents)

        if not chunks:
            raise ValueError("Document splitting produced no chunks.")

        embeddings = self.embedding_pipeline.embed_chunks(chunks)

        if embeddings.size == 0:
            raise ValueError("No embeddings were generated.")

        self.metadata = []

        for chunk in chunks:
            self.metadata.append({
                "text": chunk.page_content,
                "source": chunk.metadata.get("source", "Unknown"),
                "page": chunk.metadata.get("page", "Unknown"),
            })

        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(embeddings)

        self.save()

        print(f"[INFO] Vector store built with {self.index.ntotal} vectors.")

    def save(self):
        if self.index is None:
            raise ValueError("Cannot save an empty FAISS index.")

        faiss.write_index(self.index, self.faiss_path)

        with open(self.meta_path, "wb") as file:
            pickle.dump(self.metadata, file)

        print("[INFO] FAISS index and metadata saved.")

    def load(self):
        if not (
            os.path.exists(self.faiss_path)
            and os.path.exists(self.meta_path)
        ):
            raise FileNotFoundError("FAISS index or metadata file is missing.")

        self.index = faiss.read_index(self.faiss_path)

        with open(self.meta_path, "rb") as file:
            self.metadata = pickle.load(file)

        if self.index.ntotal != len(self.metadata):
            raise ValueError(
                "FAISS index and metadata have different numbers of entries. "
                "Rebuild the index."
            )

        print(f"[INFO] Loaded FAISS index with {self.index.ntotal} vectors.")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List:

        if self.index is None or self.index.ntotal == 0:
            print("[WARNING] FAISS index is empty.")
            return []

        if query_embedding.ndim != 2:
            raise ValueError("Query embedding must be a 2D array.")

        if query_embedding.shape[1] != self.index.d:
            raise ValueError(
                "Query embedding dimension does not match FAISS index. "
                "Rebuild the index using the same embedding model."
            )

        top_k = min(top_k, self.index.ntotal)

        distances, indices = self.index.search(
            query_embedding,
            top_k,
        )

        results = []

        for idx, distance in zip(indices[0], distances[0]):
            # FAISS can return -1 when there are not enough results.
            if idx < 0 or idx >= len(self.metadata):
                continue

            results.append({
                "index": int(idx),
                "distance": float(distance),
                "metadata": self.metadata[int(idx)],
            })

        return results

    def query(self, query_text: str, top_k: int = 5) -> List:
        print(f"\n[INFO] Searching for: {query_text}")

        query_embedding = self.embedding_pipeline.embed_query(query_text)

        return self.search(query_embedding, top_k=top_k)