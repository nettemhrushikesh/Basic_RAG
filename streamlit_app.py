
import streamlit as st
import time

from src.search import RAGSearch


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Basic RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #212121;
    color: #ffffff;
}

/* Header */
header[data-testid="stHeader"] {
    background-color: #212121;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #171717;
}

/* Chat messages */
.stChatMessage {
    background-color: transparent;
    border: none;
}

/* Chat input */
.stChatInput textarea {
    background-color: #303030;
    color: white;
}

/* Buttons */
.stButton button {
    border-radius: 10px;
}

/* Response text */
p {
    line-height: 1.7;
}

/* Hide Streamlit footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------
# INITIALIZE RAG
# -----------------------------------

@st.cache_resource
def initialize_rag():

    return RAGSearch(
        persist_dir="faiss_store",
        data_dir="data",
        embedding_model="all-MiniLM-L6-v2",
        llm_model="gemini-3.8-flash",
        rebuild_index=False,
    )


# -----------------------------------
# SESSION STATE
# -----------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag" not in st.session_state:
    st.session_state.rag = None


# -----------------------------------
# SIDEBAR
# -----------------------------------

with st.sidebar:

    st.title("🤖 Basic RAG")

    st.caption("Your personal document assistant")

    st.divider()

    if st.button(
        "＋ New Chat",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.subheader("Configuration")

    st.markdown("""
    **Embedding Model**

    `all-MiniLM-L6-v2`

    **Vector Database**

    `FAISS`

    **LLM**

    `Gemini`

    **Retrieval**

    `Top 3 chunks`
    """)

    st.divider()

    if st.button(
        "Clear Chat History",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    st.caption("Basic RAG Assistant · Streamlit")


# -----------------------------------
# MAIN CHAT INTERFACE
# -----------------------------------

st.title("Basic RAG Assistant")

st.caption(
    "Ask questions about your documents. "
    "I'll retrieve relevant information and generate answers."
)

# Initialize backend
if st.session_state.rag is None:

    with st.spinner("Initializing RAG system..."):

        try:
            st.session_state.rag = initialize_rag()

        except Exception as e:
            st.error(f"Failed to initialize RAG: {e}")
            st.stop()


# -----------------------------------
# WELCOME SCREEN
# -----------------------------------

if not st.session_state.messages:

    st.markdown(
        "<h3 style='text-align:center; margin-top:100px;'>"
        "How can I help you today?"
        "</h3>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center; color:gray;'>"
        "Ask something from your uploaded documents."
        "</p>",
        unsafe_allow_html=True
    )


# -----------------------------------
# DISPLAY CHAT HISTORY
# -----------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":
            st.caption(
                f"Response time: {message['time']:.2f} seconds"
            )


# -----------------------------------
# CHAT INPUT
# -----------------------------------

question = st.chat_input(
    "Ask anything about your documents..."
)


if question:

    # Display user message
    with st.chat_message("user"):

        st.markdown(question)

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            try:

                start_time = time.perf_counter()

                answer = st.session_state.rag.search_and_summarize(
                    query=question,
                    top_k=3,
                )

                end_time = time.perf_counter()

                response_time = end_time - start_time

                st.markdown(answer)

                st.caption(
                    f"Response time: {response_time:.2f} seconds"
                )

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "time": response_time
                })

            except Exception as e:

                error_message = f"Something went wrong: {str(e)}"

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "time": 0.0
                })
