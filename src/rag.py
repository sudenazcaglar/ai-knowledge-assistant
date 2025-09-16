# src/rag.py
from __future__ import annotations

import os
from typing import List, Tuple

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.runnables import Runnable
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

from .prompts import rag_prompt_template


def split_documents(
    docs: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)


def build_vectorstore(docs, embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
    embeddings = HuggingFaceEmbeddings(model_name=embed_model)
    return Chroma.from_documents(documents=docs, embedding=embeddings)


def build_retriever(vectordb, k: int = 4):
    return vectordb.as_retriever(search_kwargs={"k": k})


def build_langchain_chain(
    chat_model: str = "gpt-4o-mini",
    embed_model: str = "text-embedding-3-small",
    k: int = 4
) -> Tuple[Runnable, int]:
    
    llm = ChatOpenAI(
        model=chat_model,
        temperature=0.1,
        api_key=os.getenv("OPENAI_API_KEY")
    )

    def assemble_chain(docs: List[Document]) -> Tuple[Runnable, int]:
        chunks = split_documents(docs)
        vectordb = build_vectorstore(chunks, embed_model=embed_model)
        retriever = build_retriever(vectordb, k=k)

        prompt = rag_prompt_template()
        doc_chain = create_stuff_documents_chain(llm, prompt)
        rag_chain: Runnable = create_retrieval_chain(retriever, doc_chain)

        return rag_chain, len(chunks)
    
    return assemble_chain, 0