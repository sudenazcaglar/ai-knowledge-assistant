from langchain_core.prompts import ChatPromptTemplate

RAW_SYSTEM_PROMPT = """You are a helpful assistant. Answer the user's question clearly and concisely.
If you are not sure, say you are not sure. Do not fabricate specific facts."""

RAG_SYSTEM_PROMPT = """You are a helpful assistant answering questions **only** using the provided context.
If the answer isn't in the context, say you don't know.
Always cite brief snippets (with bullet points) from the retrieved context that support your answer."""

def raw_prompt_template():
    return ChatPromptTemplate.from_messages(
        [("system", RAW_SYSTEM_PROMPT), ("human", "{question}")]
    )

def rag_prompt_template():
    return ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("human", "Question: {input}\n\nContext:\n{context}")
        ]
    )
