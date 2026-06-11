import streamlit as st
import os
from src.rag_pipeline import build_vectorstore, get_rag_chain
from src.document_loader import load_documents

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌾 Farming Knowledge Bot",
    page_icon="🌾",
    layout="centered"
)

st.title("🌾 Farming Knowledge Bot")
st.markdown("Upload farming documents (PDF, TXT) and ask any agriculture question!")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDFs or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. Upload farming docs 📄")
    st.markdown("2. Bot reads & indexes them 🔍")
    st.markdown("3. Ask any crop question 🌱")
    st.markdown("4. Get accurate answers ✅")

    st.markdown("---")
    st.markdown("**Example questions:**")
    st.markdown("- What fertilizer is best for wheat?")
    st.markdown("- How to treat tomato blight?")
    st.markdown("- Best irrigation method for rice?")

# ── Session state ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "docs_loaded" not in st.session_state:
    st.session_state.docs_loaded = False

# ── Process uploaded files ────────────────────────────────────────────────────
if uploaded_files and not st.session_state.docs_loaded:
    with st.spinner("📚 Reading and indexing your documents..."):
        # Save uploaded files temporarily
        saved_paths = []
        for file in uploaded_files:
            save_path = f"docs/{file.name}"
            with open(save_path, "wb") as f:
                f.write(file.read())
            saved_paths.append(save_path)

        # Load and build vectorstore
        documents = load_documents(saved_paths)
        vectorstore = build_vectorstore(documents)
        st.session_state.rag_chain = get_rag_chain(vectorstore)
        st.session_state.docs_loaded = True

    st.success(f"✅ {len(uploaded_files)} document(s) indexed! Start asking questions.")

elif not uploaded_files and not st.session_state.docs_loaded:
    st.info("👈 Upload farming documents from the sidebar to get started.")

# ── Chat interface ─────────────────────────────────────────────────────────────
if st.session_state.docs_loaded:
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User input
    user_question = st.chat_input("Ask a farming question...")

    if user_question:
        # Show user message
        with st.chat_message("user"):
            st.markdown(user_question)
        st.session_state.chat_history.append({"role": "user", "content": user_question})

        # Get bot response
        with st.chat_message("assistant"):
            with st.spinner("🌱 Thinking..."):
                response = st.session_state.rag_chain.invoke({
                    "input": user_question,
                    "chat_history": st.session_state.chat_history
                })
                answer = response["answer"]
                st.markdown(answer)

                # Show source documents in expander
                if "context" in response and response["context"]:
                    with st.expander("📄 Sources used"):
                        for i, doc in enumerate(response["context"], 1):
                            source = doc.metadata.get("source", "Unknown")
                            st.markdown(f"**Source {i}:** `{source}`")
                            st.markdown(f"> {doc.page_content[:300]}...")
                            st.markdown("---")

        st.session_state.chat_history.append({"role": "assistant", "content": answer})

# ── Reset button ──────────────────────────────────────────────────────────────
if st.session_state.docs_loaded:
    if st.button("🔄 Reset & Upload New Documents"):
        st.session_state.chat_history = []
        st.session_state.rag_chain = None
        st.session_state.docs_loaded = False
        st.rerun()
