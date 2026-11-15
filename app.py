from src.data_loader import load_all_documents
# from src.embedding import EmbeddingPipeline
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch


if __name__ == "__main__":
    # docs = load_all_documents("data")
    store = FaissVectorStore("faiss_store")
    # chunks=EmbeddingPipeline().chunk_documents(docs)
    # chunkvector=EmbeddingPipeline().embed_chunks(chunks)
    # store.build_from_documents(docs)
    store.load()
    # print(store.query("who is nettem hrushikesh??")

    rag_search = RAGSearch()
    query = "what is in the lighthouse?"
    summary = rag_search.search_and_summarize(query, top_k=2)
    print("Summary:", summary)