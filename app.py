import os
import io
from typing import List
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from src.loaders import load_documents
from src.rag import build_langchain_chain
from src.prompts import raw_prompt_template

load_dotenv()

DEFAULT_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
DEFAULT_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

st.set_page_config(page_title="AI Knowledge Assistant", page_icon="🤖")
st.title("🤖 AI Knowledge Assistant")
st.caption("Compare **Raw LLM API** vs **LangChain RAG** on your own documents.")

# Sidebar: API and model selection
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OPENAI_API_KEY", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    os.environ["OPENAI_API_KEY"] = api_key
    chat_model = st.text_input("Chat Model", value=DEFAULT_CHAT_MODEL, help="Example: gpt-4o-mini")
    embed_model = st.text_input("Hugging Face Embedding Model", value=DEFAULT_EMBED_MODEL, help="Example: sentence-transformers/all-MiniLM-L6-v2")
    top_k = st.slider("Retriever top_k", 2, 8, 4)
    temperature = st.slider("Raw LLM temperature", 0.0, 1.0, 0.2, 0.1)

    st.markdown("---")
    st.write("**Upload files (PDF/TXT/CSV)** to use with LangChain RAG.")
    uploads = st.file_uploader("Files", type=["pdf", "txt", "csv"], accept_multiple_files=True)

# Validation for API key
if not api_key:
    st.warning("Please set your OPENAI_API_KEY in the sidebar to run the demo.")
    st.stop()

# Prepare OpenAI client
client = OpenAI(api_key=api_key)

# Store docs in session
if "docs_paths" not in st.session_state:
    st.session_state.docs_paths = []

# Save uploaded files to tmp and keep paths
saved_paths: List[str] = []
if uploads:
    os.makedirs("tmp_uploads", exist_ok=True)
    for up in uploads:
        path = os.path.join("tmp_uploads", up.name)
        with open(path, "wb") as f:
            f.write(up.read())
        saved_paths.append(path)

if saved_paths:
    st.session_state.docs_paths = saved_paths

col1, col2 = st.columns(2)
with col1:
    st.subheader("Raw LLM API")
with col2:
    st.subheader("LangChain RAG")

question = st.text_input("Ask a question:", placeholder="Example: What is this PDF about?")

run = st.button("Run")

# Use the raw LLM directly
def raw_llm_chat(question: str, model: str, temperature: float) -> str:
    prompt = raw_prompt_template().format_messages(question=question)
    system_msg, human_msg = prompt
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_msg.content},
            {"role": "user", "content": human_msg.content},
        ],
        temperature=temperature,
    )
    return resp.choices[0].message.content

# Cache chain to avoid rebuilding embeddings
if "rag_chain_factory" not in st.session_state:
    st.session_state.rag_chain_factory = None
if "chunks_count" not in st.session_state:
    st.session_state.chunks_count = 0

# Build chain factory
def ensure_chain_factory():
    st.session_state.rag_chain_factory = build_langchain_chain(
        chat_model=chat_model, embed_model=embed_model, k=top_k
    )

# UI results
left, right = st.columns(2)

if run and question.strip():
    with left:
        st.write("**Raw LLM Answer:**")
        try:
            answer = raw_llm_chat(question, model=chat_model, temperature=temperature)
            st.write(answer)
        except Exception as e:
            st.error(f"Raw LLM error: {e}")

    with right:
        st.write("**LangChain RAG Answer:**")
        if not st.session_state.docs_paths:
            st.warning("No documents uploaded. Please upload files in the sidebar to use RAG.")
        else:
            try:
                docs = load_documents(st.session_state.docs_paths)
                if st.session_state.rag_chain_factory is None:
                    ensure_chain_factory()
                assemble_chain, _ = st.session_state.rag_chain_factory
                rag_chain, chunks = assemble_chain(docs)
                st.session_state.chunks_count = chunks
                result = rag_chain.invoke({"input": question})
                # create_retrieval_chain returns {'input', 'context', 'answer'}
                st.write(result.get("answer", ""))
                with st.expander("Show supporting context chunks"):
                    ctx_docs = result.get("context") or []
                    for i, d in enumerate(ctx_docs, 1):
                        st.markdown(f"**Chunk {i}:**")
                        st.write(d.page_content[:1200] + ("..." if len(d.page_content) > 1200 else ""))
                        if d.metadata:
                            st.caption(str(d.metadata))
                st.caption(f"Chunks in index: {st.session_state.chunks_count}")
            except Exception as e:
                st.error(f"LangChain error: {e}")

st.markdown("---")
st.markdown("Built with LangChain & Streamlit • Document Q&A")
