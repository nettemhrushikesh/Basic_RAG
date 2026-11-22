from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


class EmbeddingPipeline:

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):

        self.model = SentenceTransformer(model_name)

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk_documents(self, documents: List) -> List:

        chunks = self.text_splitter.split_documents(documents)

        print(f"[INFO] Created {len(chunks)} chunks.")

        return chunks

    def embed_chunks(self, chunks: List) -> np.ndarray:

        texts = [chunk.page_content for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:

        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
        )

        return np.asarray(embedding, dtype=np.float32)
