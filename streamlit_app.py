
import streamlit as st
import time
import tempfile
import shutil
import base64

from pathlib import Path
from src.search import RAGSearch


# ==========================================
# PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

LOGO_PATH = BASE_DIR / "assets" / "basic_rag_logo.png"


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Basic RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# LOAD CUSTOM CSS
# ==========================================

def load_css():

    css_path = BASE_DIR / "style.css"

    with open(css_path, "r", encoding="utf-8") as file:

        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )


load_css()


# ==========================================
# LOGO RENDERING
# ==========================================

def render_logo(max_width=300):

    if not LOGO_PATH.exists():
        st.warning("Logo file not found.")
        return

    with open(LOGO_PATH, "rb") as logo_file:

        logo_base64 = base64.b64encode(
            logo_file.read()
        ).decode("utf-8")

    st.markdown(
        f"""
        <div class="brand-logo" style="max-width: {max_width}px;">
            <img
                src="data:image/png;base64,{logo_base64}"
                alt="Basic RAG Logo"
            >
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# RAG INITIALIZATION
# ==========================================

@st.cache_resource
def initialize_preloaded_rag():

    return RAGSearch(
        persist_dir="faiss_store",
        data_dir="data",
        embedding_model="all-MiniLM-L6-v2",
        llm_model="gemini-3.8-flash",
        rebuild_index=False
    )


# ==========================================
# USER UPLOAD RAG INITIALIZATION
# ==========================================

def initialize_uploaded_rag(uploaded_files):

    # Create a unique temporary directory for this session.
    temp_root = tempfile.mkdtemp(
        prefix="basic_rag_user_"
    )

    data_dir = Path(temp_root) / "data"
    persist_dir = Path(temp_root) / "faiss_store"

    data_dir.mkdir(parents=True, exist_ok=True)

    try:

        # Save uploaded PDFs.
        for index, uploaded_file in enumerate(uploaded_files):

            safe_name = Path(uploaded_file.name).name

            file_path = data_dir / f"{index}_{safe_name}"

            file_path.write_bytes(
                uploaded_file.getvalue()
            )

        # Build a separate RAG index for this session.
        rag = RAGSearch(
            persist_dir=str(persist_dir),
            data_dir=str(data_dir),
            embedding_model="all-MiniLM-L6-v2",
            llm_model="gemini-3.8-flash",
            rebuild_index=True,
        )

        return rag, temp_root

    except Exception:

        shutil.rmtree(
            temp_root,
            ignore_errors=True
        )

        raise


# ==========================================
# SESSION STATE
# ==========================================

if "preloaded_rag" not in st.session_state:
    st.session_state.preloaded_rag = None

if "upload_rag" not in st.session_state:
    st.session_state.upload_rag = None

if "upload_temp_dir" not in st.session_state:
    st.session_state.upload_temp_dir = None

if "messages_by_mode" not in st.session_state:

    st.session_state.messages_by_mode = {
        "Preloaded PDFs": [],
        "Upload Your PDFs": [],
    }


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🤖 Basic RAG")

    render_logo(max_width=300)

    st.caption("Your personal document assistant")

    st.divider()

    mode = st.radio(
        "Choose document source",
        [
            "Upload Your PDFs",
            "Preloaded PDFs"
        ],
        index=0
    )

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
        "＋ New Chat",
        use_container_width=True
    ):

        st.session_state.messages_by_mode[mode] = []

        st.rerun()

    if st.button(
        "Clear Current Chat",
        use_container_width=True
    ):

        st.session_state.messages_by_mode[mode] = []

        st.rerun()

    if mode == "Upload Your PDFs":

        if st.button(
            "Remove Uploaded Documents",
            use_container_width=True
        ):

            old_dir = st.session_state.upload_temp_dir

            if old_dir:

                shutil.rmtree(
                    old_dir,
                    ignore_errors=True
                )

            st.session_state.upload_rag = None
            st.session_state.upload_temp_dir = None
            st.session_state.messages_by_mode[mode] = []

            st.rerun()

    st.divider()

    st.caption("Basic RAG Assistant · Streamlit")


# ==========================================
# MAIN INTERFACE
# ==========================================

active_rag = None

col1, col2, col3 = st.columns([1, 2, 1])

with col2:

    render_logo(max_width=320)


st.markdown(
    """
    <h3 style="text-align:center;">
        Ask your documents anything.
    </h3>
    """,
    unsafe_allow_html=True
)

st.title("Basic RAG Assistant")


if mode == "Preloaded PDFs":

    st.caption(
        "Ask questions about the documents already stored "
        "in the application's data folder."
    )

else:

    st.caption(
        "Upload your own PDFs and ask questions about their content."
    )


# ==========================================
# PRELOADED PDF MODE
# ==========================================

if mode == "Preloaded PDFs":

    if st.session_state.preloaded_rag is None:

        with st.spinner(
            "Initializing preloaded RAG system..."
        ):

            try:

                st.session_state.preloaded_rag = (
                    initialize_preloaded_rag()
                )

            except Exception as e:

                st.error(
                    f"Could not initialize preloaded documents: {e}"
                )

                st.info(
                    "Check that the data folder or an existing "
                    "FAISS index is available."
                )

    active_rag = st.session_state.preloaded_rag


# ==========================================
# USER PDF UPLOAD MODE
# ==========================================

else:

    uploaded_files = st.file_uploader(
        "Upload your PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload multiple PDF files."
    )

    if uploaded_files:

        st.write("### Selected documents")

        for file in uploaded_files:

            st.write(f"📄 {file.name}")

        if st.button(
            "Process PDFs",
            type="primary",
            use_container_width=True,
        ):

            with st.spinner(
                "Processing PDFs and building your private index..."
            ):

                try:

                    new_rag, new_temp_dir = initialize_uploaded_rag(
                        uploaded_files
                    )

                    # Replace the previous index only
                    # after the new index builds successfully.

                    old_dir = st.session_state.upload_temp_dir

                    st.session_state.upload_rag = new_rag

                    st.session_state.upload_temp_dir = new_temp_dir

                    if old_dir:

                        shutil.rmtree(
                            old_dir,
                            ignore_errors=True
                        )

                    st.session_state.messages_by_mode[mode] = []

                    st.success(
                        "Your PDFs have been processed successfully!"
                    )

                except Exception as e:

                    st.error(
                        f"PDF processing failed: {e}"
                    )

    active_rag = st.session_state.upload_rag

    if active_rag is None:

        st.info(
            "Upload your PDFs and click 'Process PDFs' "
            "before starting a conversation."
        )


# ==========================================
# CHAT HISTORY
# ==========================================

messages = st.session_state.messages_by_mode[mode]


if active_rag is not None:

    if not messages:

        st.markdown(
            """
            <h3 style="text-align:center; margin-top:70px;">
                How can I help you today?
            </h3>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <p style="text-align:center; color:#AABBD0;">
                Ask something about your documents.
            </p>
            """,
            unsafe_allow_html=True
        )

    # Display previous messages.
    for message in messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                st.caption(
                    f"Response time: {message['time']:.2f} seconds"
                )

    # ======================================
    # CHAT INPUT
    # ======================================

    question = st.chat_input(
        "Ask anything about your documents..."
    )

    if question:

        with st.chat_message("user"):

            st.markdown(question)

        messages.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    start_time = time.perf_counter()

                    answer = active_rag.search_and_summarize(
                        query=question,
                        top_k=3,
                    )

                    response_time = (
                        time.perf_counter() - start_time
                    )

                    st.markdown(answer)

                    st.caption(
                        f"Response time: {response_time:.2f} seconds"
                    )

                    messages.append({
                        "role": "assistant",
                        "content": answer,
                        "time": response_time,
                    })

                except Exception as e:

                    error_message = (
                        f"Something went wrong: {str(e)}"
                    )

                    st.error(error_message)

                    messages.append({
                        "role": "assistant",
                        "content": error_message,
                        "time": 0.0,
                    })
