
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from src.vectorstore import FaissVectorStore
from src.data_loader import load_all_documents

load_dotenv()


class RAGSearch:

    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "gemini-3.8-flash"
    ):

        self.vectorstore = FaissVectorStore(
            persist_dir,
            embedding_model
        )

        # Check whether FAISS index and metadata exist
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")

        if not (
            os.path.exists(faiss_path)
            and os.path.exists(meta_path)
        ):

            print("[INFO] FAISS index not found. Building new index...")

            docs = load_all_documents("data")

            self.vectorstore.build_from_documents(docs)

        else:

            print("[INFO] Existing FAISS index found. Loading...")
            self.vectorstore.load()

        # Initialize Gemini
        self.llm = ChatGoogleGenerativeAI(
            model=llm_model,
            temperature=0
        )

        print(f"[INFO] Gemini LLM initialized: {llm_model}")

    def search_and_summarize(
        self,
        query: str,
        top_k: int = 5
    ) -> str:

        # Step 1: Retrieve relevant documents
        results = self.vectorstore.query(
            query,
            top_k=top_k
        )

        # Step 2: Extract retrieved text
        texts = [
            r["metadata"].get("text", "")
            for r in results
            if r.get("metadata")
        ]

        context = "\n\n".join(texts)

        if not context.strip():
            return "No relevant documents found."

        # Step 3: Create prompt
        prompt = f"""
You are a helpful RAG assistant.

Answer the question using only the provided context.

Rules:
- Do not invent information.
- Do not use outside knowledge.
- If the answer is not available, say you don't know.
- Give a clear and concise answer.

Context:
{context}

Question:
{query}

Answer:
"""

        # Step 4: Send prompt to Gemini
        response = self.llm.invoke(prompt)

        # Step 5: Process Gemini response
        content = response.content

        if isinstance(content, str):
            answer = content

        elif isinstance(content, list):
            answer_parts = []

            for item in content:
                if isinstance(item, str):
                    answer_parts.append(item)

                elif isinstance(item, dict):
                    if item.get("type") == "text":
                        answer_parts.append(
                            item.get("text", "")
                        )

            answer = "\n".join(answer_parts)

        else:
            answer = str(content)

        return answer.strip()
