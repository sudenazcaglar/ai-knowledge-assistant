from __future__ import annotations
from typing import List
import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_core.documents import Document

SUPPORTED_EXTS = {".pdf", ".txt", ".csv"}

def load_documents(file_paths: List[str]) -> List[Document]:
    docs: List[Document] = []
    for p in file_paths:
        ext = os.path.splitext(p)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(p)
            docs.extend(loader.load())
        elif ext == ".txt":
            loader = TextLoader(p, encoding="utf-8")
            docs.extend(loader.load())
        elif ext == ".csv":
            loader = CSVLoader(p)
            docs.extend(loader.load())
        else:
            loader = TextLoader(p, encoding="utf-8")
            docs.extend(loader.load())
    return docs
