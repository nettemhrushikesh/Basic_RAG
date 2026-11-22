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
        data_dir: str = "data",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "gemini-3.8-flash",
        rebuild_index: bool = False,        # Make sure to change it to T/F : If the documents are processed the 1st time set it to "True"
    ):

        self.vectorstore = FaissVectorStore(
            persist_dir=persist_dir,
            embedding_model=embedding_model,
        )

        index_exists = (
            os.path.exists(self.vectorstore.faiss_path)
            and os.path.exists(self.vectorstore.meta_path)
        )

        if rebuild_index or not index_exists:
            print("[INFO] Building a new FAISS index...")

            documents = load_all_documents(data_dir)

            if not documents:
                raise ValueError(
                    f"No documents found in the directory: {data_dir}"
                )

            self.vectorstore.build_from_documents(documents)

        else:
            print("[INFO] Existing FAISS index found. Loading...")
            self.vectorstore.load()

        self.llm = ChatGoogleGenerativeAI(
            model=llm_model,
            temperature=0,
        )

        print(f"[INFO] Gemini initialized: {llm_model}")

    def search_and_summarize(
        self,
        query: str,
        top_k: int = 5,
    ) -> str:

        results = self.vectorstore.query(
            query,
            top_k=top_k,
        )

        if not results:
            return "No relevant documents found."

        texts = []

        print("\n========== RETRIEVED CHUNKS ==========")

        for i, result in enumerate(results, start=1):
            metadata = result.get("metadata") or {}
            text = metadata.get("text", "")

            print(f"\nChunk {i}")
            print(f"Distance: {result['distance']}")
            print(f"Source: {metadata.get('source', 'Unknown')}")
            print(f"Page: {metadata.get('page', 'Unknown')}")
            print(f"Text: {text[:700]}")

            if text.strip():
                texts.append(text)

        context = "\n\n".join(texts)

        if not context.strip():
            return "No relevant text found in the retrieved documents."

        print("\n========== CONTEXT SENT TO GEMINI ==========")
        print(context)
        print("============================================\n")

        prompt = f"""
You are a helpful document question-answering assistant.

Answer the question using only the information in the context below.

Instructions:
- Look carefully through all the context before answering.
- If the answer is explicitly stated, provide it directly.
- Do not use outside knowledge.
- Do not invent facts.
- If the context does not contain the answer, say:
  "I don't know based on the provided documents."
- Keep the answer clear and concise.

Context:
{context}

Question:
{query}

Answer:
"""

        response = self.llm.invoke(prompt)

        content = response.content

        if isinstance(content, str):
            answer = content

        elif isinstance(content, list):
            answer_parts = []

            for item in content:
                if isinstance(item, str):
                    answer_parts.append(item)

                elif isinstance(item, dict) and item.get("type") == "text":
                    answer_parts.append(item.get("text", ""))

            answer = "\n".join(answer_parts)

        else:
            answer = str(content)

        return answer.strip()