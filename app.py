
import time
from src.search import RAGSearch


def main():

    rag = RAGSearch(
        persist_dir="faiss_store",
        data_dir="data",
        embedding_model="all-MiniLM-L6-v2",
        llm_model="gemini-3.8-flash",
        rebuild_index=False,
    )

    while True:

        question = input("\nAsk a question (or type 'exit'): ")

        if question.lower() == "exit":
            break

        # Start timer
        start_time = time.perf_counter()

        answer = rag.search_and_summarize(
            query=question,
            top_k=3,
        )

        # Stop timer
        end_time = time.perf_counter()

        response_time = end_time - start_time

        print("\n========== ANSWER ==========")
        print(answer)

        print("\n========== PERFORMANCE ==========")
        print(f"Response Time: {response_time:.2f} seconds")


if __name__ == "__main__":
    main()
